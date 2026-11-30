"""Build the archived external-field hook against a compiled RASPA2 checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


def once(source, old, new):
    assert source.count(old) == 1, (old[:100], source.count(old))
    return source.replace(old, new, 1)


def insert_at_function(source, function, old, new):
    a = source.index(function)
    b = source.index(old, a)
    return source[:b] + new + source[b:]


def patch_energy(source):
    source = once(source, '#include "spacegroup.h"', '#include "spacegroup.h"\n#include "field_energy.h"')
    # Full-energy path, one field term per molecule, independent of the host model.
    source = insert_at_function(source, 'int CalculateFrameworkAdsorbateVDWEnergy(void)',
        '    type=Adsorbates[CurrentSystem][i].Type;',
        '    UHostAdsorbateVDW[CurrentSystem]+=cdft_field_adsorbate_energy(i,NULL);\n')
    # Translation and rotation trial deltas are handled here. The CBMC swap path
    # uses the exact correction after growth/retrace in mc_moves.c.
    start=source.index('int CalculateFrameworkAdsorbateVDWEnergyDifference(int m,int comp,int New,int Old')
    head,tail=source[:start],source[start:]
    assert tail.startswith('int CalculateFrameworkAdsorbateVDWEnergyDifference(')
    tail=tail.replace('  UHostVDWDelta[CurrentSystem]=0.0;',
        '''  UHostVDWDelta[CurrentSystem]=0.0;
  if(New) UHostVDWDelta[CurrentSystem]+=cdft_field_trial_energy(comp,TrialPosition[CurrentSystem]);
  if(Old) UHostVDWDelta[CurrentSystem]-=cdft_field_adsorbate_energy(m,NULL);''',1)
    source=head+tail
    return source


def patch_force(source):
    source = once(source, '#include "spectra.h"', '#include "spectra.h"\n#include "field_energy.h"')
    source = insert_at_function(source, 'void CalculateFrameworkAdsorbateVDWForce(void)',
        '    TypeMolA=Adsorbates[CurrentSystem][i].Type;',
        '''    {
      double fz,mass=0.0,m;
      int a;
      UHostAdsorbateVDW[CurrentSystem]+=cdft_field_adsorbate_energy(i,&fz);
      for(a=0;a<Adsorbates[CurrentSystem][i].NumberOfAtoms;a++)
        mass+=PseudoAtoms[Adsorbates[CurrentSystem][i].Atoms[a].Type].Mass;
      for(a=0;a<Adsorbates[CurrentSystem][i].NumberOfAtoms;a++) {
        m=PseudoAtoms[Adsorbates[CurrentSystem][i].Atoms[a].Type].Mass;
        Adsorbates[CurrentSystem][i].Atoms[a].Force.z+=fz*m/mass;
      }
    }
''')
    return source


def patch_moves(source):
    source = once(source, '#include "output.h"', '#include "output.h"\n#include "field_energy.h"')
    start = source.index('int SwapAddAdsorbateMove(void)')
    end = source.index('void SwapAddMove(void)', start)
    chunk = source[start:end]
    chunk = once(chunk, '  if (OVERLAP) return 0;',
        '''  if (OVERLAP) return 0;
  /* CBMC proposals were generated with the original force field. An exact
   * post-growth field factor restores detailed balance for physical COM V. */
  {
    double field=cdft_field_trial_energy(CurrentComponent,TrialPosition[CurrentSystem]);
    RosenbluthNew*=exp(-Beta[CurrentSystem]*field);
    UHostVDWNew[CurrentSystem]+=field;
  }''')
    source = source[:start] + chunk + source[end:]
    start = source.index('int SwapRemoveAdsorbateMove(void)')
    end = source.index('void SwapRemoveMove(void)', start)
    chunk = source[start:end]
    chunk = once(chunk, '  if (OVERLAP) return 0;',
        '''  if (OVERLAP) return 0;
  {
    double field=cdft_field_adsorbate_energy(CurrentAdsorbateMolecule,NULL);
    RosenbluthOld*=exp(-Beta[CurrentSystem]*field);
    UHostVDWOld[CurrentSystem]+=field;
  }''')
    return source[:start] + chunk + source[end:]


def patch_monte_carlo(source):
    source = once(source, '#include "mc_moves.h"', '#include "mc_moves.h"\n#include "field_energy.h"')
    marker = 'void DebugEnergyStatus(void);'
    helper = r'''
/* Binary records: attempted moves, N, box Lz, tracked host VDW,
 * independently recomputed field, then N physical COM z values. */
static unsigned long long cdft_field_trials=0,cdft_field_last=0;
static unsigned long long cdft_field_target=1000000000ULL;
static unsigned long long cdft_field_stride=100000ULL;
static FILE *cdft_field_frames=NULL;
static void cdft_field_snapshot(int force)
{
  int i,j,n; double head[5],z,z0,dz,m,mass,weighted,L;
  if(!force && cdft_field_trials-cdft_field_last<cdft_field_stride) return;
  if(NumberOfSystems!=1) {fprintf(stderr,"Field sampler requires one box\n");exit(3);}
  if(!cdft_field_frames) {
    cdft_field_frames=fopen("field_frames.f64","wb");
    if(!cdft_field_frames) {perror("field_frames.f64");exit(3);}
  }
  n=NumberOfAdsorbateMolecules[CurrentSystem];L=Box[CurrentSystem].cz;
  head[0]=(double)cdft_field_trials;head[1]=(double)n;head[2]=L;
  head[3]=UHostAdsorbateVDW[CurrentSystem];head[4]=0;
  for(i=0;i<n;i++) head[4]+=cdft_field_adsorbate_energy(i,NULL);
  if(fwrite(head,sizeof(double),5,cdft_field_frames)!=5) exit(3);
  for(i=0;i<n;i++) {
    z0=Adsorbates[CurrentSystem][i].Atoms[0].Position.z;
    mass=weighted=0;
    for(j=0;j<Adsorbates[CurrentSystem][i].NumberOfAtoms;j++) {
      m=PseudoAtoms[Adsorbates[CurrentSystem][i].Atoms[j].Type].Mass;
      dz=Adsorbates[CurrentSystem][i].Atoms[j].Position.z-z0;
      dz-=L*nearbyint(dz/L);weighted+=m*dz;mass+=m;
    }
    if(mass<=0) exit(3);
    z=z0+weighted/mass;z-=L*floor(z/L);
    if(fwrite(&z,sizeof(double),1,cdft_field_frames)!=1) exit(3);
  }
  fflush(cdft_field_frames);cdft_field_last=cdft_field_trials;
}
'''
    source = once(source, marker, helper+'\n'+marker)
    start = source.index('SimulationStage=PRODUCTION;')
    idx = source.index('for(j=0;j<NumberOfSteps;j++)', start)
    brace = source.index('{', idx)+1
    source = source[:brace]+'''
          if(cdft_field_trials>=cdft_field_target) {
            CurrentSystem=SelectedSystem;
            cdft_field_snapshot(1);
            if(cdft_field_frames) {fclose(cdft_field_frames);cdft_field_frames=NULL;}
            NumberOfCycles=CurrentCycle+1;break;
          }
          cdft_field_trials++;
'''+source[brace:]
    start = source.index('SimulationStage=PRODUCTION;')
    idx = source.index('SampleRadialDistributionFunction(SAMPLE);', start)
    source = source[:idx]+'cdft_field_snapshot(0);\n        '+source[idx:]
    marker='int main('; assert marker not in source
    # Configuration is read lazily at the first production cycle.
    idx=source.index('SimulationStage=PRODUCTION;')
    source=source[:idx]+'''{
      char *s=getenv("CDFT_FIELD_TARGET_TRIALS");
      if(s && *s) cdft_field_target=strtoull(s,NULL,10);
      s=getenv("CDFT_FIELD_SAMPLE_EVERY");
      if(s && *s) cdft_field_stride=strtoull(s,NULL,10);
      if(!cdft_field_target || !cdft_field_stride) {fprintf(stderr,"Invalid field trial target/stride\\n");exit(3);}
    }
    '''+source[idx:]
    return source


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def patch_exact_warmup(source):
    source=source.replace('void DebugEnergyStatus(void);',
        '''static unsigned long long cdft_field_warmup_trials=0ULL;
static unsigned long long cdft_field_warmup_target=0ULL;
void DebugEnergyStatus(void);''',1)
    marker='SimulationStage=POSITION_INITIALIZATION;'
    assert source.count(marker)==1
    source=source.replace(marker,
        '''{
      char *s=getenv("CDFT_FIELD_WARMUP_TRIALS");
      if(!s || !*s) {fprintf(stderr,"CDFT_FIELD_WARMUP_TRIALS required\\n");exit(3);}
      cdft_field_warmup_target=strtoull(s,NULL,10);
    }
    '''+marker,1)
    start=source.index(marker)
    idx=source.index('for(j=0;j<NumberOfSteps;j++)',start)
    brace=source.index('{',idx)+1
    source=source[:brace]+'''
          if(cdft_field_warmup_trials>=cdft_field_warmup_target) {
            NumberOfInitializationCycles=CurrentCycle+1;break;
          }
          cdft_field_warmup_trials++;
'''+source[brace:]
    start=source.index(marker)
    idx=source.index('InitializesEnergiesAllSystems();',start)
    source=source[:idx]+'''fprintf(stderr,"CDFT_FIELD_WARMUP_ATTEMPTED=%llu\\n",cdft_field_warmup_trials);
    '''+source[idx:]
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raspa_source", type=Path, help="built RASPA2 checkout root")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--cc", default=os.environ.get("CC", "cc"))
    parser.add_argument("--ar", default=os.environ.get("AR", "ar"))
    args = parser.parse_args()
    source = args.raspa_source.resolve() / "src"
    base_archive = source / ".libs/libraspa2.a"
    if not base_archive.is_file():
        parser.error(f"missing {base_archive}; build the RASPA2 static library first")
    if sys.byteorder != "little":
        parser.error("the native COM stream requires a little-endian build")

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    archive = out / "libraspa2_field.a"
    shutil.copy2(base_archive, archive)
    report = {
        "upstream_archive_sha256": sha(base_archive),
        "field_header_sha256": sha(here / "field_energy.h"),
        "sources": {},
    }
    patches = {
        "framework_energy": patch_energy,
        "framework_force": patch_force,
        "mc_moves": patch_moves,
        "monte_carlo": lambda code: patch_exact_warmup(patch_monte_carlo(code)),
    }
    includes = [f"-I{source}", f"-I{here}"]
    archive_members = subprocess.check_output([args.ar, "t", archive], text=True).splitlines()
    for name, patch in patches.items():
        original = source / f"{name}.c"
        target = out / f"field_{name}.c"
        target.write_text(patch(original.read_text()))
        report["sources"][name] = {"upstream": sha(original), "patched": sha(target)}
        obj = target.with_suffix(".o")
        subprocess.run([args.cc, "-O3", "-fPIC", *includes, "-c", target, "-o", obj], check=True)
        member = f"{name}.o"
        if archive_members.count(member) != 1:
            raise RuntimeError(f"expected exactly one {member} in {base_archive}")
        subprocess.run([args.ar, "d", archive, member], check=True)
        subprocess.run([args.ar, "r", archive, obj], check=True)
    makefile = (source / "Makefile").read_text()
    optional_flags = []
    for variable in ("LDFLAGS", "LIBS"):
        match = re.search(rf"^{variable}\s*=([^\n]*)$", makefile, re.MULTILINE)
        if match:
            optional_flags.extend(shlex.split(match.group(1)))
    engine = out / "field_simulate_segment_gcmc"
    subprocess.run([args.cc, "-O2", *includes, source / "main.c", archive,
                    *optional_flags, "-lm", "-o", engine], check=True)
    report["engine_sha256"] = sha(engine)
    (out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(engine)


if __name__ == "__main__":
    main()
