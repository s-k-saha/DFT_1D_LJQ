#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <fftw3.h>
#include<limits.h>
#include "utility.h"

#define MIN(x,y) ((x<y)? x : y)
#define MAX(x,y) ((x>y)? x : y)

#define PI 3.14159265358979
#define R 0.5
#define sigma 1
#define dx 0.001
#define rc 2.5

#define N 99999
#define L (dx*N)

#define K (N/2+1)//Nx/2+1 
#define NiR (R/dx)
#define NiLJ ((int)(rc/dx))//rc/dz
#define R2 R*R
#define R3 R2*R

#define NGFREQ 3


const double alpha=0.01;
const double rmin=pow(2.,1./6);
double eps=1.0;
double eps_i=1.403153153172973;

double rhob_solvent=0.0;//0.6039361095188667//
double rhob_solute=0.0;//0.019845282259923474//

double mu_solvent=0.0;
double mu_solute=0.0;

double Vq=0.0;
double lambdaB=0.0;


double ew=0.0;
double dev[3];
int Nbatch;
//0:solvent,1:cation,2:anion
double rho[3][N],rhonew[3][N],rhocopy[N],Vext[N],rhotemp[N],Ufilter[N],phi[N],psi[N];

double d1[N],d2[N],d01[N],d02[N],d[N],g1[N],g2[N];

double n0[N],n1[N],n2[N],n3[N],n1v[N],n2v[N];
double dphidn0[N],dphidn1[N],dphidn2[N],dphidn3[N],dphidn1v[N],dphidn2v[N];
double c1[3][N];
double c1_temp[N],c1_LJ[3][N],fHS[N];

void getomega2(),getomega3(),getomega1(),getomega0(),getomega1v(),getomega2v(),getn(),getc1_fmt(),getVext(),rhoinit(),rhocpy(),filterrho(),iterate(int),getUfilterFFT(),getc1_LJ(),getc1_LJ_i(int,int,double),get_mu(),get_fHS();
void add_c(double*, double*),add_cv(double*, double*);
void conv_FFT(double*, fftw_complex*,double*);
void write_rho(double,int),read_params(),initialize_dataframes(int,double*),initialize_all_dataframes(),getpsi();

double getOmega();

fftw_complex  omega3[K];
fftw_complex  omega2[K];
fftw_complex  omega1[K];
fftw_complex  omega0[K];

fftw_complex omega1v[K];
fftw_complex omega2v[K];
fftw_complex UfilterFFT[K];

void getomega2()
{
	double dk=2.*PI/L;
	double k=0.;
	omega2[0][0]=4.*PI*R2;
	omega2[0][1]=0.;
	
	for(int i=1;i<K;i++)
	{
		k=dk*i;
		omega2[i][0]=4.*PI*R/k*sin(k*R);
		omega2[i][1]=0.;
	}
}

void get_mu()
{
	double rhob=rhob_solvent+2.*rhob_solute;
	double eta = (rhob)*(4./3*PI*R3);
	mu_solvent=log(rhob_solvent) + (14.*eta-13.*eta*eta+5.*eta*eta*eta)/(2.*(1.-eta)*(1.-eta)*(1.-eta)) - log(1.-eta) - (1.171861897)*(4.*PI*rhob_solvent)*eps - (1.171861897)*(8.*PI*rhob_solute)*eps_i;
	
	mu_solute=log(rhob_solute) + (14.*eta-13.*eta*eta+5.*eta*eta*eta)/(2.*(1.-eta)*(1.-eta)*(1.-eta)) - log(1.-eta) - (1.171861897)*(4.*PI*rhob_solvent)*eps_i;
	
	printf("mu_solvent:%f\nmu_solute:%f\n",mu_solvent,mu_solute);
}

void getomega3()
{
	double dk=2.*PI/L;
	double k=0.;
	omega3[0][0]=4./3*PI*R2*R;
	omega3[0][1]=0.;
	
	for(int i=1;i<K;i++)
	{
		k=dk*i;
		omega3[i][0]=4.*PI/(k*k*k)*(sin(k*R)-k*R*cos(k*R));//2.*PI*R2/k*sin(k*R) - (2.*PI/(k*k*k))*(2.*k*R*cos(k*R)+(-2.+k*k*R2)*sin(k*R));
		omega3[i][1]=0.;
	}
}

void getomega1()
{
	for(int i=0;i<K;i++)
	{
		omega1[i][0]=omega2[i][0]/(4.*PI*R);
		omega1[i][1]=0.0;
	}
}

void getomega0()
{
	for(int i=0;i<K;i++)
	{
		omega0[i][0]=omega2[i][0]/(4.*PI*R2);
		omega0[i][1]=0.0;
	}
}

void getomega2v()
{
	double dk=2.*PI/L;
	double k=0.;
	omega2v[0][0]=0.0;
	omega2v[0][1]=0.;
	
	for(int i=1;i<K;i++)
	{
		k=dk*i;
		omega2v[i][0]=0.0;
		omega2v[i][1]=(-4.*PI)*(-k*R*cos(k*R)+sin(k*R))/(k*k);
	}
}

void getomega1v()
{
	for(int i=0;i<K;i++)
	{
		omega1v[i][0]=0.0;
		omega1v[i][1]=omega2v[i][1]/(4.*PI*R);
	}
}


void getn()
{
	for(int i=0;i<N;i++)
	{
		n0[i]=0;
		n1[i]=0;
		n2[i]=0;
		n3[i]=0;
		n1v[i]=0;
		n2v[i]=0;
	}
	
	conv_FFT(rhocopy, omega0, n0);
	conv_FFT(rhocopy, omega1, n1);
	conv_FFT(rhocopy, omega2,n2);
	conv_FFT(rhocopy, omega3, n3);
	conv_FFT(rhocopy, omega1v, n1v);
	conv_FFT(rhocopy, omega2v, n2v);
}

void conv_FFT(double *f, fftw_complex *fft_g,double *h2)
{
	fftw_complex *fft_f=fftw_alloc_complex((size_t) K);
	fftw_complex *fft_h=fftw_alloc_complex((size_t) K);
	
	
	fftw_plan ff = fftw_plan_dft_r2c_1d(N, f, fft_f, FFTW_ESTIMATE);
  fftw_execute(ff);
	
  
  
  for (int i = 0; i < K; ++i) {
        double a = fft_f[i][0], b = fft_f[i][1];
        double c = fft_g[i][0], d = fft_g[i][1]; 
        fft_h[i][0] = a*c - b*d;
        fft_h[i][1] = a*d + b*c;
    }
  
  
	fftw_plan fh= fftw_plan_dft_c2r_1d(N,fft_h,h2,FFTW_ESTIMATE);
	fftw_execute(fh);
	
	
	fftw_destroy_plan(ff);
	fftw_destroy_plan(fh);
	
	
	for(int i=0;i<N;i++)
	h2[i]=(h2[i]/N);
	
	fftw_free(fft_f);
  fftw_free(fft_h);
}

void add_c(double *c1, double *c1_temp)
{
	for(int i=0;i<N;i++)
	c1[i]-=c1_temp[i];
}

void add_cv(double *c1, double *c1_temp)
{
	for(int i=0;i<N;i++)
	c1[i]+=c1_temp[i];
}


void getc1_fmt()
{
	
		for(int i=0;i<N;i++)
			{
				dphidn0[i] = -log(1-n3[i]);
				dphidn1[i] =  n2[i]/(1-n3[i]);
				dphidn2[i] = n1[i]/(1-n3[i]) + (3*n2[i]*n2[i] - 3*(n2v[i]*n2v[i]))/(24*PI*(1-n3[i])*(1-n3[i]));
				dphidn3[i] = n0[i]/(1-n3[i]) + (n1[i]*n2[i] - n1v[i]*n2v[i])/(1-n3[i])/(1-n3[i]) + (n2[i]*n2[i]*n2[i] - 3*n2[i]*(n2v[i]*n2v[i]))/12/PI/(1-n3[i])/(1-n3[i])/(1-n3[i]);
				dphidn1v[i] = -n2v[i]/(1-n3[i]);
				dphidn2v[i] = -n1v[i]/(1-n3[i]) - 3*n2[i]*n2v[i]/(12*PI*(1-n3[i])*(1-n3[i]));
			}
	

		for(int i=0;i<N;i++)
			{
				c1[0][i]=0.;
				c1[1][i]=0.;
				c1[2][i]=0.;
			}
	
	conv_FFT(dphidn0, omega0, c1_temp);
	add_c(c1[0],c1_temp);
	add_c(c1[1],c1_temp);
	add_c(c1[2],c1_temp);
	
	conv_FFT(dphidn1, omega1, c1_temp);
	add_c(c1[0],c1_temp);
	add_c(c1[1],c1_temp);
	add_c(c1[2],c1_temp);
	
	
	conv_FFT(dphidn2, omega2, c1_temp);
	add_c(c1[0],c1_temp);
	add_c(c1[1],c1_temp);
	add_c(c1[2],c1_temp);
	
	
	conv_FFT(dphidn3, omega3, c1_temp);
	add_c(c1[0],c1_temp);
	add_c(c1[1],c1_temp);
	add_c(c1[2],c1_temp);
	
	conv_FFT(dphidn1v, omega1v, c1_temp);
	add_c(c1[0],c1_temp);
	add_c(c1[1],c1_temp);
	add_c(c1[2],c1_temp);
	
	conv_FFT(dphidn2v, omega2v, c1_temp);
	add_c(c1[0],c1_temp);
	add_c(c1[1],c1_temp);
	add_c(c1[2],c1_temp);
	
}

void getVext(){
	for(int i=0;i<NiR;i++)
		Vext[i]=1000.;

	for(int i=NiR;i<N;i++)
		Vext[i] = eps*ew*(2./15*pow(dx*i,-9)-pow(dx*i,-3));
}

void rhoinit(){
	for(int i=NiR;i<N;i++)
	{
		rho[0][i]=rhob_solvent*exp(-Vext[i]);
		rho[1][i]=rhob_solute*exp(-Vext[i]);
		rho[2][i]=rhob_solute*exp(-Vext[i]);
	}
	for(int i=0;i<NiR;i++)
	rho[0][i]=rho[1][i]=rho[2][i]=0.0;
}

void rhocpy()
{
	for(int i=0;i<N;i++)
		rhocopy[i]=(rho[0][i]+rho[1][i]+rho[2][i]);
	
	for(int i=N-NiR+1;i<N;i++)
		rhocopy[i]=0.0;
}


void filterrho()
{
	for(int i=N-3*NiLJ;i<N;i++)
		{
			rho[0][i]=rhob_solvent;
			rho[1][i]=rhob_solute;
			rho[2][i]=rhob_solute;
		}
}

void iterate(int iter){	
	rhocpy();
	getn();
	get_fHS();
	getc1_fmt();
	getc1_LJ();
	
	getpsi();
	dev[0]=dev[1]=dev[2]=0.;
	
	int iend=N-3*NiLJ;
	double ip0101=0.,ip0202=0.,ip0102=0.,ipn01=0.,ipn02=0.,a1=0.,a2=0.,norm=0.;
	double muex_solvent=mu_solvent-log(rhob_solvent);
	double muex_solute=mu_solute-log(rhob_solute);
	
	//printf("%f %f\n",muex,-c1[N/2]);
	for(int i=0;i<N;i++)
	{	
		rhonew[0][i]=rhob_solvent*exp(-Vext[i]+c1[0][i]+muex_solvent);
		rhonew[1][i]=rhob_solute*exp(-Vext[i]+c1[1][i]+muex_solute-lambdaB*psi[i]);
		rhonew[2][i]=rhob_solute*exp(-Vext[i]+c1[2][i]+muex_solute+lambdaB*psi[i]);
	}
	
	
	
	for(int i=0;i<iend;i++)
	{
		d[i]=(rhonew[0][i]-rho[0][i]);
		dev[0]+=fabs(d[i]);
		
		d[i]=(rhonew[1][i]-rho[1][i]);
		dev[1]+=fabs(d[i]);
		
		d[i]=(rhonew[2][i]-rho[2][i]);
		dev[2]+=fabs(d[i]);
	}
	/*
	if(iter==0)
	for(int i=0;i<iend;i++)
	{
		g2[i]=rhonew[i];
		d2[i]=d[i];
	}
	if(iter==1)
	for(int i=0;i<iend;i++)
	{
		g1[i]=rhonew[i];
		d1[i]=d[i];
	}
	if(iter>1)
	for(int i=0;i<iend;i++)
	{
		d01[i]=d[i]-d1[i];
		d02[i]=d[i]-d2[i];
		ip0101+=d01[i]*d01[i];
		ip0202+=d02[i]*d02[i];
		ip0102+=d01[i]*d02[i];
		ipn01+=d[i]*d01[i];
		ipn02+=d[i]*d02[i];
	}
	*/
	dev[0]*=dx;
	dev[1]*=dx;
	dev[2]*=dx;
	
	/*
	if(iter>3)
	{
		norm=ip0102*ip0102-ip0101*ip0202;
		a1=(ip0102*ipn02-ipn01*ip0202)/norm;
		a2=(ip0102*ipn01-ip0101*ipn02)/norm;
	}
	
	if(0)//dev<1e-3 && (iter % NGFREQ ==0))
	for(int i=0;i<iend;i++)
	rho[i]=(1-a1-a2)*rhonew[i]+a1*g1[i]+a2*g2[i];
	else
	*/
	for(int i=0;i<iend;i++)
		for(int j=0;j<3;j++)
			rho[j][i]=(1-alpha)*rho[j][i]+alpha*rhonew[j][i];
	
	//filterrho();

}

void initialize_dataframes(int Narr,double *arr)
{
	for(int i=0;i<Narr;i++)
	arr[i]=0.0;
}

void initialize_all_dataframes()
{
	for(int i=0;i<3;i++)
	{
		initialize_dataframes(N,rho[i]);
		initialize_dataframes(N,rhonew[i]);
		initialize_dataframes(N,c1[i]);
		initialize_dataframes(N,c1_LJ[i]);
	}
	
	initialize_dataframes(N,rhocopy);
	initialize_dataframes(N,Vext);
	//initialize_dataframes(N,Vext_Q);
	//initialize_dataframes(N,phi);
	//initialize_dataframes(N,psi);
	//initialize_dataframes(Nx,psi_bottom);
	//initialize_dataframes(Nx,psi_top);
	
	initialize_dataframes(N,n0);
	initialize_dataframes(N,n1);
	initialize_dataframes(N,n2);
	initialize_dataframes(N,n3);
	initialize_dataframes(N,n1v);
	initialize_dataframes(N,n2v);
	
	
	initialize_dataframes(N,dphidn0);
	initialize_dataframes(N,dphidn1);
	initialize_dataframes(N,dphidn2);
	initialize_dataframes(N,dphidn3);
	initialize_dataframes(N,dphidn1);
	initialize_dataframes(N,dphidn2);
	
	initialize_dataframes(N,c1_temp);
	initialize_dataframes(N,fHS);
	initialize_dataframes(N,phi);
	initialize_dataframes(N,psi);
	
}


void write_rho(double elapsed,int count_iter)
{
	char fname[500];
	sprintf(fname,"../data/rho1Deps%fepsi%few%fdx%frhob_solvent%frhob_solute%fL%fVq%flambdaB%f.dat",eps,eps_i,ew,dx,rhob_solvent,rhob_solute,L,Vq,lambdaB);
	FILE *F=fopen(fname,"w");
	for(int i=0;i<N;i++)
	{
		fprintf(F,"%d %f %f %f %f %f\n",i,dx*i,rho[0][i]/rhob_solvent,rho[1][i]/rhob_solute,rho[2][i]/rhob_solute,psi[i]);
	}
	double Omega=getOmega();
	//printf("%f\n",Omega);
	fprintf(F,"------------------\nOmega: %f, L (for Omega): %f\n------------------\n%d x %d cycles time: %f s\n dev_solvent :%f, dev_solute_1 :%f,dev_solute_2 :%f  ",Omega,L-R-3.*rc,Nbatch,count_iter,elapsed, dev[0],dev[1],dev[2]);
	fclose(F);
}

double getU(double z)
{
	if(z>=rc)
	return 0.;
	if(z>=rmin)
	return (.4*pow(z,-10)-pow(z,-4)-.4*pow(rc,-10)+pow(rc,-4));
	return .5*(z*z-rmin*rmin)+.4*pow(rmin,-10)-pow(rmin,-4)-.4*pow(rc,-10)+pow(rc,-4);
}

void getUfilterFFT()
{
	for(int i=1;i<=NiLJ;i++)
	{
		double z=dx*i;
		Ufilter[i]=eps*getU(z)*2*PI;
		Ufilter[N-i]=eps*getU(z)*2*PI;
	}
	Ufilter[0]=eps*getU(0.)*2*PI;
	
	
	
	fftw_plan fU = fftw_plan_dft_r2c_1d(N, Ufilter, UfilterFFT, FFTW_ESTIMATE);
	fftw_execute(fU);
	
	
	for(int i=0;i<K;i++)
	{
		UfilterFFT[i][0]*=dx;
		UfilterFFT[i][1]*=dx;
	}
	
  fftw_destroy_plan(fU);
}

void get_fHS()
{	
	for(int i=NiR;i<N;i++)
	{
		fHS[i]=-n0[i]*log(1-n3[i])+(n1[i]*n2[i]-n1v[i]*n2v[i])/(1-n3[i])+(n2[i]*n2[i]*n2[i]-3*n2[i]*n2v[i]*n2v[i])/(24*PI*(1-n3[i])*(1-n3[i]));
	}
}

void getc1_LJ()
{
	for(int i=0;i<N;i++)
	{
		c1_LJ[0][i]=0.;
		c1_LJ[1][i]=0.;
		c1_LJ[2][i]=0.;
	}
	
	getc1_LJ_i(0,0,1.);
	getc1_LJ_i(0,1,eps_i/eps);
	getc1_LJ_i(0,2,eps_i/eps);
	
	getc1_LJ_i(1,0,eps_i/eps);
	getc1_LJ_i(2,0,eps_i/eps);
}

void getc1_LJ_i(int j,int k,double factor)
{
	for(int i=0;i<N-NiLJ+1;i++)
		rhocopy[i]=rho[k][i]*factor;
	for(int i=N-NiLJ+1;i<N;i++)
		rhocopy[i]=0.0;
	
	conv_FFT(rhocopy,UfilterFFT, c1_temp);
	add_c(c1[j],c1_temp);
	add_c(c1_LJ[j],c1_temp);
}


void getpsi()
{
	for(int i=0;i<N;i++)
	{
		phi[i]=-(rho[1][i]-rho[2][i]);
	}
	double psi_left=Vq;
	double psi_right=0.;
	
	poisson_1D(dx, N,psi_left,psi_right,phi,psi);
}


double getOmega()
{
	double om_id=0.;
	double om_ex_LJ=0.;
	double om_ex_HS=0.;
	double om_ex_Q=0.;
	
	double om_den_bulk=0.;
	//double om_q=0.;
	double om_Vext_muN=0.;
	int iend=N-3*NiLJ;
	
	for(int i=NiR;i<iend;i++)
	{
		for(int j=0;j<3;j++)
			om_id+=rho[j][i]*(log(rho[j][i])-1);
		om_ex_HS+=fHS[i];
	}
	om_den_bulk=rho[0][iend-1]*(log(rho[0][iend-1])-1)+rho[1][iend-1]*(log(rho[1][iend-1])-1)+rho[2][iend-1]*(log(rho[2][iend-1])-1)+fHS[iend-1];
	
	for(int i=NiR;i<iend;i++)
	{
		om_Vext_muN+= -rho[0][i]*mu_solvent+rho[0][i]*Vext[i];
		om_Vext_muN+= -rho[1][i]*mu_solute+rho[1][i]*Vext[i];
		om_Vext_muN+= -rho[2][i]*mu_solute+rho[2][i]*Vext[i];
		
	}
	om_den_bulk+=-rho[0][iend-1]*mu_solvent+rho[0][iend-1]*Vext[iend-1]-rho[1][iend-1]*mu_solute+rho[1][iend-1]*Vext[iend-1]-rho[2][iend-1]*mu_solute+rho[2][iend-1]*Vext[iend-1];
	
	for(int i=NiR;i<iend;i++)
	{	
		for(int j=0;j<3;j++)
			om_ex_LJ+= -.5*c1_LJ[j][i]*rho[j][i];
	}
	
	om_den_bulk+= -.5*c1_LJ[0][iend-1]*rho[0][iend-1]-.5*c1_LJ[1][iend-1]*rho[1][iend-1]-.5*c1_LJ[2][iend-1]*rho[2][iend-1];
	
	for(int i=NiR;i<iend;i++)
	{
		om_ex_Q += .5*psi[i]*phi[i]; 
	}
	
	
	om_ex_Q*=dx;
	om_Vext_muN*=dx;
	om_id*=dx;
	om_ex_HS*=dx;
	om_ex_LJ*=dx;
	printf("id:%f ;HS:%f ;LJ:%f ;Q:%f ;om_den(bulk): %f\n",om_id,om_ex_HS,om_ex_LJ,om_ex_Q,om_den_bulk);
	return om_id+om_ex_HS+om_Vext_muN+om_ex_LJ+om_ex_Q;
}

void read_params()
{
	FILE *fp=fopen("params.txt", "r");
	char line[256];
	while (fgets(line, sizeof(line), fp)) 
	{
    if (sscanf(line, "lambdaB=%lf", &lambdaB) == 1) continue;
    if (sscanf(line, "Vq=%lf", &Vq) == 1) continue;
    if (sscanf(line, "ew=%lf", &ew) == 1) continue;
    if (sscanf(line, "eps=%lf", &eps) == 1) continue;
    if (sscanf(line, "eps_i=%lf", &eps_i) == 1) continue;
    if (sscanf(line, "rhob_solvent=%lf", &rhob_solvent) == 1) continue;
    if (sscanf(line, "rhob_solute=%lf", &rhob_solute) == 1) continue; 
    if (sscanf(line, "Nbatch=%d", &Nbatch) == 1) continue;
  }
	
  printf("\n----------------\nparams:\nlambdaB:%f\nVq:%f\nNbatch:%d\new:%f\neps:%f\neps_i:%f\nrhob_solvent:%f\nrhob_solute:%f\n----------------\n",lambdaB,Vq,Nbatch,ew,eps,eps_i,rhob_solvent,rhob_solute); 
  fclose(fp);
}

void main(int argc,char *argv[])
{
	read_params();
	initialize_all_dataframes();
	
	clock_t start = clock();clock_t end;
	double elapsed;
	
	get_mu();
	getVext();
	rhoinit();
	getUfilterFFT();
	getomega3();
	getomega2();
	getomega1();
	getomega0();
	getomega2v();
	getomega1v();
	
	
	for(int i=0;i<INT_MAX;++i)
	{	
		for(int j=0;j<Nbatch;j++)
			iterate(i*Nbatch+j);
		end = clock();
		elapsed = (double)(end - start) / CLOCKS_PER_SEC;
		write_rho(elapsed,i);
		printf("%d x %d batches; dev: %lf; time: %f s\n",i,Nbatch,dev[0],elapsed);
	}
}


