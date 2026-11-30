/* Isolated planar external field for the PRL-style GCMC experiment.
 * All energies are RASPA internal units; configuration coefficients are beta V.
 * Only orthorhombic, single-system MC is supported by the field engine.
 */
#ifndef CDFT_FIELD_ENERGY_H
#define CDFT_FIELD_ENERGY_H
static int cdft_field_loaded=0, cdft_field_gauss_n=0, cdft_field_well_on=0;
static double cdft_field_s,cdft_field_w,cdft_field_p;
static double cdft_field_h[10],cdft_field_mu[10],cdft_field_sig[10];

static void cdft_field_load(void)
{
  FILE *f; char key[32],*path; int i;
  if(cdft_field_loaded) return;
  path=getenv("CDFT_FIELD_FILE");
  if(!path || !*path) {fprintf(stderr,"CDFT_FIELD_FILE is required\n");exit(3);}
  f=fopen(path,"r");
  if(!f) {perror(path);exit(3);}
  if(fscanf(f,"%31s",key)!=1 || strcmp(key,"well") ||
     fscanf(f,"%d %lf %lf %lf",&cdft_field_well_on,&cdft_field_s,&cdft_field_w,&cdft_field_p)!=4)
    {fprintf(stderr,"Invalid field well record\n");exit(3);}
  if(fscanf(f,"%31s",key)!=1 || strcmp(key,"gauss") ||
     fscanf(f,"%d",&cdft_field_gauss_n)!=1 || cdft_field_gauss_n<0 || cdft_field_gauss_n>10)
    {fprintf(stderr,"Invalid field gauss record\n");exit(3);}
  for(i=0;i<cdft_field_gauss_n;i++)
    if(fscanf(f,"%lf %lf %lf",cdft_field_h+i,cdft_field_mu+i,cdft_field_sig+i)!=3 || cdft_field_sig[i]<=0)
      {fprintf(stderr,"Invalid field Gaussian\n");exit(3);}
  fclose(f);
  if(cdft_field_well_on && (cdft_field_s<0 || cdft_field_w<=0 || cdft_field_w>=1 || cdft_field_p<=1))
    {fprintf(stderr,"Invalid field well parameters\n");exit(3);}
  cdft_field_loaded=1;
}

static double cdft_field_beta(double z,double *derivative)
{
  double L=Box[CurrentSystem].cz,zz,x,edge,t,y,dy=0,v=0;int i;
  cdft_field_load();
  if(L<=0 || fabs(Box[CurrentSystem].az)>1e-12 || fabs(Box[CurrentSystem].bz)>1e-12)
    {fprintf(stderr,"External field requires orthorhombic positive z box\n");exit(3);}
  zz=z-L*floor(z/L);
  if(cdft_field_well_on) {
    x=zz-L/2;edge=cdft_field_w*L/2;
    if(fabs(x)>edge) {
      t=(fabs(x)-edge)/((1-cdft_field_w)*L/2);
      v+=cdft_field_s*pow(t,cdft_field_p);
      dy+=cdft_field_s*cdft_field_p*pow(t,cdft_field_p-1)*
          (x>=0?1:-1)/((1-cdft_field_w)*L/2);
    }
  }
  for(i=0;i<cdft_field_gauss_n;i++) {
    x=(zz-cdft_field_mu[i])/cdft_field_sig[i];
    y=cdft_field_h[i]*exp(-0.5*x*x);
    v+=y;dy-=y*x/cdft_field_sig[i];
  }
  if(derivative) *derivative=dy;
  return v;
}

static double cdft_field_com_z(int comp,const POINT *positions)
{
  int j;double z0=positions[0].z,mass=0,weighted=0,L=Box[CurrentSystem].cz,m,dz;
  for(j=0;j<Components[comp].NumberOfAtoms;j++) {
    m=PseudoAtoms[Components[comp].Type[j]].Mass;
    dz=positions[j].z-z0;dz-=L*nearbyint(dz/L);
    weighted+=m*dz;mass+=m;
  }
  if(mass<=0) {fprintf(stderr,"Nonpositive molecular mass\n");exit(3);}
  return z0+weighted/mass;
}

static double cdft_field_trial_energy(int comp,const POINT *positions)
{
  return cdft_field_beta(cdft_field_com_z(comp,positions),NULL)/Beta[CurrentSystem];
}

static double cdft_field_adsorbate_energy(int molecule,double *force_z)
{
  int j,comp=Adsorbates[CurrentSystem][molecule].Type;
  double z0=Adsorbates[CurrentSystem][molecule].Atoms[0].Position.z;
  double L=Box[CurrentSystem].cz,mass=0,weighted=0,m,dz,derivative;
  for(j=0;j<Adsorbates[CurrentSystem][molecule].NumberOfAtoms;j++) {
    m=PseudoAtoms[Adsorbates[CurrentSystem][molecule].Atoms[j].Type].Mass;
    dz=Adsorbates[CurrentSystem][molecule].Atoms[j].Position.z-z0;
    dz-=L*nearbyint(dz/L);weighted+=m*dz;mass+=m;
  }
  if(mass<=0 || comp<0) {fprintf(stderr,"Invalid molecular COM\n");exit(3);}
  m=cdft_field_beta(z0+weighted/mass,&derivative)/Beta[CurrentSystem];
  if(force_z) *force_z=-derivative/Beta[CurrentSystem];
  return m;
}
#endif
