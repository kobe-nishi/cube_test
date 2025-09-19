#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <random>
#include <algorithm>
#include <vector>

#include <helper_cuda.h> 
#include <helper_functions.h>

#include <thrust/extrema.h>
#include <thrust/device_ptr.h>
#include <thrust/inner_product.h>
#include <thrust/transform.h>
#include <thrust/functional.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include "mydef.h"
#include "malloc.h"

#define THREAD 128

template<typename T>
T thrust_sum(T *value, int n)
{
  thrust::device_ptr<T> start(value);
  thrust::device_ptr<T> end(value+n);
  return thrust::reduce(start, end);
}
template<typename T>
T thrust_inner_product(T *vec1, T *vec2, int n)
{
  thrust::device_ptr<T> start(vec1);
  thrust::device_ptr<T> end(vec1+n);
  thrust::device_ptr<T> vec(vec2);
  return thrust::inner_product(start, end, vec, 0.0);
}
template<typename T>
T thrust_nrm2(T *vec1, int n)
{
  T nrm2 = thrust_inner_product(vec1, vec1, n);
	return sqrt(nrm2);
}
template<typename T>
void thrust_plus(T *vecTo, T *vecA, int n)
{
  thrust::device_ptr<T> start(vecTo);
  thrust::device_ptr<T> end(vecTo+n);
  thrust::device_ptr<T> vec(vecA);
  thrust::plus<T> op;
  thrust::transform(start, end, vec, start, op);
}
template<typename T>
void thrust_saxpy(T *vecTo, T *vecA, T a, int n)
{
  thrust::device_ptr<T> Y_begin(vecTo);
  thrust::device_ptr<T> X_begin(vecA);
  thrust::device_ptr<T> X_end(vecA+n);
  thrust::transform(X_begin, X_end, Y_begin, Y_begin, a*thrust::placeholders::_1+thrust::placeholders::_2);
}
__device__ static float atomicMax(float* address, float val)
{
        int* address_as_i = (int*) address;
            int old = *address_as_i, assumed;
                do {
                            assumed = old;
                                    old = ::atomicCAS(address_as_i, assumed,
                                                __float_as_int(::fmaxf(val, __int_as_float(assumed))));
                                        } while (assumed != old);
                                            return __int_as_float(old);
}
/*----- tensor algebla -----*/
__host__ __device__ void dotProduct_3x3_3x3(double *AB, const double *A, const double *B)
{
	#pragma unroll
	for (int i=0; i<3; i++){
		#pragma unroll
		for (int j=0; j<3; j++){
			AB[3*i+j] = A[3*i+0]*B[3*0+j] + A[3*i+1]*B[3*1+j] + A[3*i+2]*B[3*2+j];
		}
	}
}
__host__ __device__ void rightCauchyGreen(double *FtF, const double *F)
{
	#pragma unroll
	for (int i=0; i<3; i++){
		#pragma unroll
		for (int j=0; j<3; j++){
			FtF[3*i+j] = F[i]*F[j] + F[3+i]*F[3+j] + F[6+i]*F[6+j];
		}
	}
}
__host__ __device__ void pushForward(double *FtCF, const double *F, const double *C)
{
	double FtC[9]{0};
	#pragma unroll
	for (int i=0; i<3; i++){
		#pragma unroll
		for (int j=0; j<3; j++){
			FtC[3*i+j] = F[3*0+i]*C[3*0+j] + F[3*1+i]*C[3*1+j] + F[3*2+i]*C[3*2+j];
		}
	}
	#pragma unroll
	for (int i=0; i<3; i++){
		#pragma unroll
		for (int j=0; j<3; j++){
			FtCF[3*i+j] = FtC[3*i+0]*F[3*0+j] + FtC[3*i+1]*F[3*1+j] + FtC[3*i+2]*F[3*2+j];
		}
	}
}
__host__ __device__ void inverse_3x3(double *Ainv, const double *A)
{
	double detA = A[0]*( A[4]*A[8] - A[7]*A[5] )
							+ A[1]*( A[5]*A[6] - A[3]*A[8] )
							+ A[2]*( A[7]*A[3] - A[4]*A[6] );
	double detA_inv = 1/detA;
	Ainv[0] = (  A[4]*A[8] - A[5]*A[7] ) *detA_inv;
	Ainv[1] = ( -A[1]*A[8] + A[2]*A[7] ) *detA_inv;
	Ainv[2] = (  A[1]*A[5] - A[2]*A[4] ) *detA_inv;
	Ainv[3] = ( -A[3]*A[8] + A[5]*A[6] ) *detA_inv;
	Ainv[4] = (  A[0]*A[8] - A[2]*A[6] ) *detA_inv;
	Ainv[5] = ( -A[0]*A[5] + A[2]*A[3] ) *detA_inv;
	Ainv[6] = (  A[3]*A[7] - A[4]*A[6] ) *detA_inv;
	Ainv[7] = ( -A[0]*A[7] + A[1]*A[6] ) *detA_inv;
	Ainv[8] = (  A[0]*A[4] - A[1]*A[3] ) *detA_inv;
}
//==========================================
__host__ __device__ double rightCauchyGreenScalar(double *I4, const double *C, const double *circle)
{
    I4[0] = 0.0;
    #pragma unroll
    for (int i=0; i<3; i++){
        #pragma unroll
        for (int j=0; j<3; j++){
            I4[0] += C[3*i+j]*circle[i]*circle[j];
        }
    }
    return I4[0];
}
    
__host__ __device__ void cal_fiber(double *fiber_S, double fiber_prefactor, const double *M)
{
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            fiber_S[3*i+j] = fiber_prefactor * M[i] * M[j];
        }
    }
}

__global__ void calc_r_and_z(const double *X,double *r_array ,double *z_array,int N){
    int id = blockDim.x*blockIdx.x + threadIdx.x;
    if (id >= N) return;

    double x = X[3*id+0];
    double y = X[3*id+1];
    double z = X[3*id+2];

    r_array[id] = sqrt(x*x + y*y);
    z_array[id] = z;
}

double calculateMedian(std::vector<double>& values)
{
    std::sort(values.begin(), values.end());
    int n = values.size();
    if (n % 2 == 0) {
        return (values[n / 2 - 1] + values[n / 2]) / 2.0;
    } else {
        return values[n / 2];
    }
}

__host__ __device__ void volumeGrowth
(
    double       *Fg,
    const double *Fg_ev,
    const double *X
)
{

    for(int i=0; i<9; i++) Fg[i] = 0.0;
    Fg[0] = 1.0;
    Fg[4] = 1.0;
    Fg[8] = 1.0;

    #if defined(CIRCULE_GROWTH)
            double circle_direction[3]{0};
            circle_direction[0] = X[1]/r;
            circle_direction[1] = -X[0]/r;
            circle_direction[2] = 0.0;
            for(int i=0; i<9; i++){
                Fg[i] += (Fg_ev[1]-1)*circle_direction[i/3]*circle_direction[i%3];
            }
    #endif

    #if defined(AXIAL_GROWTH)
            double axial[3]{0};
            axial[0] = 0.0;
            axial[1] = 0.0;
            axial[2] = 1.0;
            for(int i=0; i<9; i++){
                Fg[i] += (Fg_ev[0]-1.0)*axial[i/3]*axial[i%3];
            }
    #endif

    #if defined(TEST_GROWTH_SIEDE)
            double side[3]{0};
            side[0] = 0.0;
            side[1] = 1.0;
            side[2] = 0.0;
            for(int i=0; i<9; i++){
                Fg[i] += (Fg_ev[1]-1.0)*side[i/3]*side[i%3];
            }
    #endif
}

__host__ __device__ void calStress(
	      double *x,
	      double *dxi_dX,
	      double *F,
	      double *Fg,
	      double *S,
	      double *Dmat,
	const int     nn,
	const int     nen,
	const int    *ien,
	const double *Xcp,
	const double *ucp,
    const double *Fgcp,
	const double *N,
	const double *dN_d1,
	const double *dN_d2,
	const double *dN_d3,
    const int    fg_constracted,
    const double z_min,
    const double dz
)
{
	double X[3]{0};
	double dX_dxi[9]{0};
	double dx_dxi[9]{0};
    double Fg_ev[9]{0};

	
	for (int in = 0; in < nen; in++) {

		int idcp = ien[in];
		double tmp_N = N[in];
		double tmp_dNd[3];
		tmp_dNd[0] = dN_d1[in];
		tmp_dNd[1] = dN_d2[in];
		tmp_dNd[2] = dN_d3[in];

		#pragma unroll
		for (int ix = 0; ix<3; ix++){

			double tmpX = Xcp[idcp+ix*nn];	
			double tmpx = ucp[idcp+ix*nn] + tmpX;

			X[ix] += tmp_N * tmpX;
			x[ix] += tmp_N * tmpx;

            Fg_ev[ix] += tmp_N * Fgcp[3*idcp+ix];
			
			#pragma unroll
			for (int jx=0; jx<3; jx++){
				dX_dxi[3*ix+jx] += tmp_dNd[jx] * tmpX;
				dx_dxi[3*ix+jx] += tmp_dNd[jx] * tmpx;
			}
			
		}
	}

	inverse_3x3(dxi_dX, dX_dxi);
	dotProduct_3x3_3x3(F, dx_dxi, dxi_dX);
	double detF  = determinant_3x3(F);
	volumeGrowth(Fg,Fg_ev, X);

	double detFg = determinant_3x3(Fg);
	double detFe = detF/detFg;
    
	double rcg[9]{0}; // right Cauchy-Green tensor: C = F^T * F
	double rcg_inv[9]{0};
	rightCauchyGreen(rcg, F);
	inverse_3x3(rcg_inv, rcg);
    
	double rcg_ine[9]{0}; // Cg = Fg^T * Fg
	double rcg_ine_inv[9]{0};
	rightCauchyGreen(rcg_ine, Fg);
	inverse_3x3(rcg_ine_inv, rcg_ine);

	double E      = YOUNGS_MODULUS;	
    // E=E/detFg;
	double nu     = POISSONS_RATIO;   // Poisson ratio
	double lambda = E*nu/(1+nu)/(1-2*nu); // Lame's constant 1
	double mu     = 0.5*E/(1+nu); // Lame's constant 2
	double k_ela  = lambda*log(detFe)-mu;

	// 2PK stress & 4th Tangent Stiffness tensor
	double delta[9]{0}; delta[0]=1.0; delta[4]=1.0; delta[8]=1.0;
	#pragma unroll
	for (int i=0; i<9; i++){
		S[i] = (mu*rcg_ine_inv[i] + k_ela*rcg_inv[i])*detFg;
	}
 
	#pragma unroll
	for(int ia=0; ia<3; ia++){
	#pragma unroll
	for(int ib=0; ib<3; ib++){
	#pragma unroll
	for(int iB=0; iB<3; iB++){
	#pragma unroll
	for(int iD=0; iD<3; iD++){
	
		double FFC=0;
	
		#pragma unroll
		for (int iA=0; iA<3; iA++){
		#pragma unroll
		for (int iC=0; iC<3; iC++){
			
			double dcinv_dc = - 0.5*( rcg_inv[3*iA+iC]*rcg_inv[3*iB+iD] + rcg_inv[3*iA+iD]*rcg_inv[3*iB+iC] );
			double cinv_cinv = rcg_inv[3*iA+iB]*rcg_inv[3*iC+iD];
			double dS_dC = 2.0*k_ela *dcinv_dc + lambda *cinv_cinv;
	
			FFC += F[3*ia+iA] * F[3*ib+iC] * dS_dC;
		}
		}

		int id = 27*ia + 9*ib + 3*iB + iD;
		Dmat[id] = delta[3*ia+ib]*S[3*iB+iD] + FFC*detFg;
	}
	}
	}
	}

}
__device__ void mergeToGlobal(
	      double *a,
	      double *b,
	      double *mass_mat,
	const int    *row_ptr,
	const int    *col_idx,
	const int    nn,
	const int    nnz,
	const int    nen,
	const int    *ien,
	const double *N,
	const double *dNB_dxi1,
	const double *dNB_dxi2,
	const double *dNB_dxi3,
	const double gw,
	const double detFg,
	const double *dxi_dX,
	const double *F,
	const double *S,
	const double *Dmat
)
{
	double detJ_inv = determinant_3x3(dxi_dX);
	double detJ = 1/detJ_inv;

	//===== Merge to Grobal Matrix =======================================================
	for (int in = 0; in < nen; in++) {
		
		double dNi_dxi[3]{0};
		dNi_dxi[0] = dNB_dxi1[in];
		dNi_dxi[1] = dNB_dxi2[in];
		dNi_dxi[2] = dNB_dxi3[in];

		double dNi_dX[3]{0};
		dNi_dX[0] = dNi_dxi[0]*dxi_dX[3*0+0] + dNi_dxi[1]*dxi_dX[3*1+0] + dNi_dxi[2]*dxi_dX[3*2+0];
		dNi_dX[1] = dNi_dxi[0]*dxi_dX[3*0+1] + dNi_dxi[1]*dxi_dX[3*1+1] + dNi_dxi[2]*dxi_dX[3*2+1];
		dNi_dX[2] = dNi_dxi[0]*dxi_dX[3*0+2] + dNi_dxi[1]*dxi_dX[3*1+2] + dNi_dxi[2]*dxi_dX[3*2+2];
		
		double elem_Fx = 0;
		double elem_Fy = 0;
		double elem_Fz = 0;
		#pragma unroll
		for (int iA=0; iA<3; iA++){
			#pragma unroll
			for (int iB=0; iB<3; iB++){
				elem_Fx -= S[3*iA+iB] * 0.5 * ( F[3*0+iB]*dNi_dX[iA] + F[3*0+iA]*dNi_dX[iB] );
				elem_Fy -= S[3*iA+iB] * 0.5 * ( F[3*1+iB]*dNi_dX[iA] + F[3*1+iA]*dNi_dX[iB] );
				elem_Fz -= S[3*iA+iB] * 0.5 * ( F[3*2+iB]*dNi_dX[iA] + F[3*2+iA]*dNi_dX[iB] );
			}
		}
		elem_Fx *= gw*detJ;
		elem_Fy *= gw*detJ;
		elem_Fz *= gw*detJ;
		
		int inode = ien[in];
		atomicAdd(&b[inode       ], elem_Fx);
		atomicAdd(&b[inode +   nn], elem_Fy);
		atomicAdd(&b[inode + 2*nn], elem_Fz);

		int start = row_ptr[ inode     ];
		int end   = row_ptr[ inode + 1 ];
		int nrow  = end - start;

		for (int jn = 0; jn < nen; jn++) {
			// int ib2 = jn;
			double mass = gw*detJ*N[in]*N[jn]*detFg;

			double dNj_dxi[3]{0};
			dNj_dxi[0] = dNB_dxi1[jn];
			dNj_dxi[1] = dNB_dxi2[jn];
			dNj_dxi[2] = dNB_dxi3[jn];

			double dNj_dX[3]{0};
			dNj_dX[0] = dNj_dxi[0]*dxi_dX[3*0+0] + dNj_dxi[1]*dxi_dX[3*1+0] + dNj_dxi[2]*dxi_dX[3*2+0];
			dNj_dX[1] = dNj_dxi[0]*dxi_dX[3*0+1] + dNj_dxi[1]*dxi_dX[3*1+1] + dNj_dxi[2]*dxi_dX[3*2+1];
			dNj_dX[2] = dNj_dxi[0]*dxi_dX[3*0+2] + dNj_dxi[1]*dxi_dX[3*1+2] + dNj_dxi[2]*dxi_dX[3*2+2];

			int jnode = ien[jn];

			for (int i=start; i<end; i++){
				if(jnode == col_idx[i]){

					for (int ix=0; ix<3; ix++){
						atomicAdd(&mass_mat[i + nrow/3*ix + nnz/3*ix], mass);
					}

					#pragma unroll
					for(int ix=0; ix<3; ix++){
					#pragma unroll
					for(int jx=0; jx<3; jx++){
						double BDB = 0;
						#pragma unroll
						for(int iB=0; iB<3; iB++){
						#pragma unroll
						for(int iD=0; iD<3; iD++){
							int id = 3*3*(3*ix + jx) + 3*iB + iD;
							BDB += dNi_dX[iB] * Dmat[id] * dNj_dX[iD];
						}
						}
						double elem_K = gw * detJ * BDB;
						atomicAdd(&a[i + nrow/3*jx + nnz/3*ix], elem_K);
		
					}
					}
					break;
				}

			}

		}
		
	}

}

__global__ void setMatrixGPU
(
	double       *a,
	double       *b,
	double       *mass_mat,
	const int    *row_ptr,
	const int    *col_idx,
	const int     nnz,
	const int     num_row,
	const int     nn,
	const int     ne,
	const int     gn_elem,
	const int    *ien,
	const int    *ien_offset,
	const double *Xcp,
	const double *ucp,
	const double *N, 
	const double *dN_d1,
	const double *dN_d2,
	const double *dN_d3,
	const double *ddN_d1d1,
	const double *ddN_d1d2,
	const double *ddN_d2d2,
	const double *gw_volume,
    const double *Fgcp,
	const int     all,
    const int    fg_constracted,
    const double z_min,
    const double dz
)
{
	int id = blockDim.x*blockIdx.x + threadIdx.x;
	if (id >= all) return;

	int ie = id / gn_elem;
	int ig = id % gn_elem;

	int ienoff = ien_offset[ie];
	int nen    = ien_offset[ie+1] - ienoff;
	int boff   = ig*nen + ienoff*gn_elem;

	double gw = gw_volume[ig];

	double x[3]{0};
	double S[9]{0};
	double F[9]{0};
	double Fg[9]{0};
	double Dmat[81]{0};
	double dxi_dX[9]{0};

	calStress(
		x, dxi_dX, F, Fg, 
		S, Dmat,
		nn, nen, 
		ien+ienoff, 
		Xcp, ucp, Fgcp,
		N    +boff,
		dN_d1+boff,
		dN_d2+boff,
		dN_d3+boff,
        fg_constracted,
        z_min,
        dz
	);

    double detFg = determinant_3x3(Fg);
	mergeToGlobal(
		a, b, mass_mat,
		row_ptr, col_idx,
		nn, nnz, nen, 
		ien+ienoff, 
		N+boff,
		dN_d1+boff,
		dN_d2+boff,
		dN_d3+boff,
		gw, detFg, dxi_dX,
		F, S, Dmat
	);

}

__global__ void applyNeumannBC(
	      double *b,
	const double *val,
	const int    *pos,
	const int     all
)
{
	int idcpWorld = blockDim.x*blockIdx.x + threadIdx.x;
	if (idcpWorld >= all) return;
	int irow = pos[idcpWorld];
	b[irow] += val[idcpWorld];
}

__global__ void newmarkb_update_first(
	      double *u,
	      double *v,
	      double *a,
	const double *du,
	const int     all
)
{
	int i = blockDim.x*blockIdx.x + threadIdx.x;
	if (i >= all) return;
	
	double a_n = a[i];
	double v_n = v[i];
	
	u[i] += du[i];
	v[i] = GAMMA/BETA/DT*du[i] + (1.0 - GAMMA/BETA)*v_n + (1 - 0.5*GAMMA/BETA)*DT*a_n; 
	a[i] = (du[i]/DT/DT - v_n/DT - (0.5 - BETA)*a_n)/BETA; 
}

__global__ void newmarkb_update(
	      double *u,
	      double *v,
	      double *a,
	const double *du,
	const int     all
)
{
	int i = blockDim.x*blockIdx.x + threadIdx.x;
	if (i >= all) return;

	u[i] += du[i];
	v[i] += du[i]*GAMMA/BETA/DT;
	a[i] += du[i]/BETA/DT/DT;
}
__global__ void newmarkb_values(
	      double *values,
	const double *mass_mat,
	const int    *row_ptr,
	const int    *col_idx,
	const int     all
)
{
	int irow = blockDim.x*blockIdx.x + threadIdx.x;
	if (irow >= all) return;

	int start = row_ptr[irow  ];
	int end   = row_ptr[irow+1];

	double k_mass = RHO/(BETA*DT*DT);
	double k_visc = VISCOSITY*GAMMA/(BETA*DT);

	for (int i=start; i<end; i++){
		values[i] = k_mass*mass_mat[i] + k_visc*mass_mat[i] + values[i];
	}
}
__global__ void newmarkb_rhs_first(
	      double *b,
	const double *mass_mat,
	const double *a,
	const double *v,
	const int    *row_ptr,
	const int    *col_idx,
	const int     all
)
{
	int irow = blockDim.x*blockIdx.x + threadIdx.x;
	if (irow >= all) return;

	double tmp = 0.0;
	int start = row_ptr[irow  ];
	int end   = row_ptr[irow+1];
	
	for (int i=start; i<end; i++){
		int icol = col_idx[i];
		tmp += mass_mat[i]*RHO/BETA * (v[icol]/DT + (0.5 - BETA)*a[icol])
		     - mass_mat[i]*VISCOSITY*((1.0-GAMMA/BETA)*v[icol] + (1.0-0.5*GAMMA/BETA)*DT*a[icol]);
	}
	b[irow] += tmp;
}
__global__ void newmarkb_rhs(
	      double *b,
	const double *mass_mat,
	const double *a,
	const double *v,
	const int    *row_ptr,
	const int    *col_idx,
	const int     all
)
{
	int irow = blockDim.x*blockIdx.x + threadIdx.x;
	if (irow >= all) return;

	double tmp = 0.0;
	int start = row_ptr[irow  ];
	int end   = row_ptr[irow+1];

	for (int i=start; i<end; i++){
		int icol = col_idx[i];
		tmp += RHO*mass_mat[i]*a[icol] + VISCOSITY*mass_mat[i]*v[icol];
	}
	b[irow] -= tmp;
}
__global__ void applyDirichletBC(
	      double *a,
	      double *b,
	const int    *row_ptr,
	const int    *col_idx,
	const int    *pos,
	const int     all
)
{
	int idcpWorld = blockDim.x*blockIdx.x + threadIdx.x;
	if (idcpWorld >= all) return;
	int irow = pos[idcpWorld];

	b[irow] = 0.0;

	int start = row_ptr[irow  ];
	int end   = row_ptr[irow+1];
	for (int i=start; i<end; i++){
		a[i] = 0.0;
		if(irow==col_idx[i]) a[i] = 1.0;
	}
}
inline int judge(const int iter, const double res, const double du_norm, const int MSiter)
{
	int flag = 0;

	static double err0[2]{0};

	if(MSiter >= MS_ITERMAX){
	
		printf("MS MAX ITERATION\n");
		flag = -1;
	
	}else 
	if(iter == 0){
	
		err0[0] = res;
		err0[1] = du_norm;
		printf("Res0: %e, %e\n", err0[0], err0[1]);
		
		if(err0[0] < TOL0 && err0[1] < TOL0) {
			printf("No displacement\n");
			flag = 0;

		}else if(isnan(res) || isnan(du_norm) ){
			printf("Nan value ditected\n");
			flag = -1;
		
		}else{
			flag = 1;
		}

	}else{

		printf("Res/Res0: %e, %e\n", res/err0[0], du_norm/err0[1]);
		
		if(isnan(res) || isnan(du_norm) || res>1e20 || du_norm>1e20){
			printf("Nan value ditected\n");
			flag = -1;
		
		}else if((res/err0[0] < TOL && du_norm/err0[1] < TOL) || (res < TOL && du_norm < TOL0)){
			flag = 0; // Converged
		
		}else{
			flag = 1;
		}
	}
	return flag;
}

void setMatrix(IGA *iga, int iter)
{
	int gn_elem = pow(iga->gn, iga->max_npd);

	{//===== Set tangent stiffness tensor and residual =====
		dim3 dim_grid, dim_block;
		int all     = iga->ne*gn_elem;
		dim_block.x = THREAD;
		dim_grid.x  = all/THREAD + MIN(1, all%THREAD);

		setMatrixGPU<<< dim_grid, dim_block >>>
		(
			iga->csr.a, iga->csr.b, iga->csr.mass_mat, iga->csr.row_ptr, iga->csr.col_idx, iga->csr.nnz, iga->csr.num_row,
			iga->nn, iga->ne, gn_elem, iga->ien, iga->ien_offset, iga->Xcp, iga->ucp,
			iga->gpN,  iga->gpdN_d1, iga->gpdN_d2, iga->gpdN_d3, iga->gpddN_d1d1, iga->gpddN_d1d2, iga->gpddN_d2d2,
			iga->gw_volume,iga->Fg, all, iga->fg_constracted, iga->z_min, iga->dz
		);
	
	}

	{// newmark-b
		dim3 grid, block;
		int all = iga->csr.num_row;
		block.x = THREAD;
		grid.x  = all/THREAD + MIN(1, all%THREAD);

		if(iter == 0){
			newmarkb_rhs_first<<<grid, block>>>(iga->csr.b, iga->csr.mass_mat, iga->a, iga->v, iga->csr.row_ptr, iga->csr.col_idx, all);
		}else{
			newmarkb_rhs<<<grid, block>>>(iga->csr.b, iga->csr.mass_mat, iga->a, iga->v, iga->csr.row_ptr, iga->csr.col_idx, all);
		}
		newmarkb_values<<<grid, block>>>(iga->csr.a, iga->csr.mass_mat, iga->csr.row_ptr, iga->csr.col_idx, all);
	}

	//===== Apply Boundary condition =====
	if(iga->bc.nbc_neu > 0){// Neumann Boundary Condition
		dim3 dim_grid, dim_block;
		int all     = iga->bc.nbc_neu;
		dim_block.x = THREAD;
		dim_grid.x  = all/THREAD + MIN(1, all%THREAD);
		applyNeumannBC<<< dim_grid, dim_block >>>
		(
			iga->csr.b, 
			iga->bc.val_neu, 
			iga->bc.pos_neu, 
			all
		);
	}
	
	if(iga->bc.nbc_dir > 0){// Dirichlet Boundary Condition
		dim3 dim_grid, dim_block;
		int all     = iga->bc.nbc_dir;
		dim_block.x = THREAD;
		dim_grid.x  = all/THREAD + MIN(1, all%THREAD);
		applyDirichletBC<<< dim_grid, dim_block >>>
		(
			iga->csr.a,
			iga->csr.b,
			iga->csr.row_ptr, 
			iga->csr.col_idx,
			iga->bc.pos_dir,
			all
		);
	}

}

__global__ void updateGrowth_longitudinalContraction_circularContractionGPU
(
          double *Fg,
          double *Fg_axial,
          double *logitudinal_goal,
          int    *logitudinal_check,
          double *axial_goal,
          double *Fg_circle,
          double *circuler_goal,
          int    *circuler_check,
          double *circle_goal,
    const double *Xcp,
    const double  dt,
    const double  z_min,
    const double  dz,
    const int     nn
)
{
    int id = blockDim.x*blockIdx.x + threadIdx.x;
    if (id >= nn) return;

    double z_soooth;
    double r = sqrt(Xcp[id+0*nn]*Xcp[id+0*nn] + Xcp[id+1*nn]*Xcp[id+1*nn]);
    double z = Xcp[id+2*nn];

    #ifdef PART_CIRCLE_GROWTH
        for(int i=0; i<NUM_GOAL; i++){
            if(circuler_check[i] == 1) *circle_goal = circuler_goal[i];
        }

        z_soooth = (-0.5)*(cos(2*M_PI/PART_RANGE*(z-PART_START)) - 1.0);

        if( z>=PART_START && z<=PART_START + PART_RANGE && *Fg_circle > *circle_goal + 1e-8){
            Fg[3*id+1] -= dt*GROWTH_RATE*z_soooth;
        }
     #endif

     #ifdef PART_AXIAL_GROWTH
        for(int i=0; i<NUM_GOAL; i++){
            if(logitudinal_check[i] == 1) *axial_goal = logitudinal_goal[i];
        }

        z_soooth = (-0.5)*(cos(2*M_PI/PART_RANGE_AXIAL*(z-PART_START_AXIAL)) - 1.0);

        if( z>=PART_START_AXIAL && z<=PART_START_AXIAL + PART_RANGE_AXIAL && *Fg_axial > *axial_goal + 1e-8){
        // if( *Fg_axial > *axial_goal + 1e-8){
            // Fg[3*id+0] -= dt*GROWTH_RATE*z_soooth*r_sooth;
            Fg[3*id+0] -= dt*GROWTH_RATE*z_soooth;
        }
    #endif

}
void updateGrowth_longitudinalContraction_circularContraction(IGA *iga,double dt)
{
        dim3 dim_grid, dim_block;
        int all     = iga->nn;
        dim_block.x = THREAD;
        dim_grid.x  = all/THREAD + MIN(1, all%THREAD);


        updateGrowth_longitudinalContraction_circularContractionGPU<<< dim_grid, dim_block >>>
        (
            iga->Fg, iga->Fg_axial, iga->logitudinal_goal, iga->logitudinal_check, iga->axial_goal, iga->Fg_circle, iga->circuler_goal, iga->circuler_check, iga->circle_goal,iga->Xcp, dt, iga->z_min,iga->dz,all
        );
        if(*iga->Fg_circle > *iga->circle_goal){
           *iga->Fg_circle  -= dt*GROWTH_RATE*(-0.5)*(cos(M_PI)-1.0);
        }
        if(*iga->Fg_axial > *iga->axial_goal){
           *iga->Fg_axial   -= dt*GROWTH_RATE*(-0.5)*(cos(M_PI)-1.0);
        }
        cudaDeviceSynchronize();
}

__global__ void updateGrowth_testGPU
(
          double *Fg,
          double *Fg_axial,
          double *logitudinal_goal,
          int    *logitudinal_check,
          double *axial_goal,
          double *Fg_circle,
          double *circuler_goal,
          int    *circuler_check,
          double *circle_goal,
    const double *Xcp,
    const double  dt,
    const double  dz,
    const int     nn
)
{
    int id = blockDim.x*blockIdx.x + threadIdx.x;
    if (id >= nn) return;


    double z_soooth;
    double r = sqrt(Xcp[id+0*nn]*Xcp[id+0*nn] + Xcp[id+1*nn]*Xcp[id+1*nn]);
    double z = Xcp[id+2*nn];

    #ifdef PART_CIRCLE_GROWTH
        for(int i=0; i<NUM_GOAL; i++){
            if(circuler_check[i] == 1) *circle_goal = circuler_goal[i];
        }

        z_soooth = (-0.5)*(cos(2*M_PI/PART_RANGE*(z-PART_START)) - 1.0);

        if( z>=PART_START && z<=PART_START + PART_RANGE && *Fg_circle > *circle_goal + 1e-8){
            Fg[3*id+1] -= dt*GROWTH_RATE*z_soooth;
        }
     #endif

     #ifdef PART_AXIAL_GROWTH
        for(int i=0; i<NUM_GOAL; i++){
            if(logitudinal_check[i] == 1) *axial_goal = logitudinal_goal[i];
        }

        z_soooth = (-0.5)*(cos(2*M_PI/PART_RANGE_AXIAL*(z-PART_START_AXIAL)) - 1.0);

        if( z>=PART_START_AXIAL && z<=PART_START_AXIAL + PART_RANGE_AXIAL && *Fg_axial < *axial_goal - 1e-8){
        // if( *Fg_axial > *axial_goal + 1e-8){
            // Fg[3*id+0] -= dt*GROWTH_RATE*z_soooth*r_sooth;
            Fg[3*id+0] += dt*GROWTH_RATE*z_soooth;
        }
    #endif


    #ifdef PART_TEST_GROWTH_SIDE
        for(int i=0; i<NUM_GOAL; i++){
            if(circuler_check[i] == 1) *circle_goal = circuler_goal[i];
        }

        if( *Fg_circle > *circle_goal + 1e-8){
            Fg[3*id+1] -= dt*GROWTH_RATE;
        }
    #endif


    #ifdef PART_TEST_GROWTH
        for(int i=0; i<NUM_GOAL; i++){
            if(logitudinal_check[i] == 1) *axial_goal = logitudinal_goal[i];
        }

        if(*Fg_axial > *axial_goal + 1e-8){
            Fg[3*id+0] -= dt*GROWTH_RATE;
        }
    #endif

}
void updateGrowth_test(IGA *iga,double dt)
{
        dim3 dim_grid, dim_block;
        int all     = iga->nn;
        dim_block.x = THREAD;
        dim_grid.x  = all/THREAD + MIN(1, all%THREAD);

        updateGrowth_testGPU<<< dim_grid, dim_block >>>
        (
            iga->Fg, iga->Fg_axial, iga->logitudinal_goal, iga->logitudinal_check, iga->axial_goal, iga->Fg_circle, iga->circuler_goal, iga->circuler_check, iga->circle_goal,iga->Xcp, dt,iga->dz,all
        );
        if(*iga->Fg_circle > *iga->circle_goal){
           *iga->Fg_circle  -= dt*GROWTH_RATE;
        }
        if(*iga->Fg_axial < *iga->axial_goal){
           *iga->Fg_axial   += dt*GROWTH_RATE*(-0.5)*(cos(M_PI)-1.0);
        }
        cudaDeviceSynchronize();
}


__global__ void cpFgGPU
(
          double *Fg,
          double *Fg_constracted_old,
    const double *Xcp,
    const double  dt,
    const double  time,
    const double  old_time,
    const int     nn
)
{
    int id = blockDim.x*blockIdx.x + threadIdx.x;
    if (id >= nn) return;

        Fg[3*id + 0] = Fg_constracted_old[3*id + 0];
        Fg[3*id + 1] = Fg_constracted_old[3*id + 1];
        Fg[3*id + 2] = Fg_constracted_old[3*id + 2];

}
void cpFg(IGA *iga,double dt, double time,double old_time)
{

    {//===== Update growth tensor =====
        dim3 dim_grid, dim_block;
        int all     = iga->nn;
        dim_block.x = THREAD;
        dim_grid.x  = all/THREAD + MIN(1, all%THREAD);

        cpFgGPU<<< dim_grid, dim_block >>>
        (
            iga->Fg, iga->Fg_constracted_old, iga->Xcp, dt, time, old_time, all
        );
    }
}
int fullNewton(IGA *iga, double time)
{
	int flag = 0;

	// ===== Iteration of Newton-Raphson method =====
	for (int NRiter=0; NRiter<NR_ITERMAX; NRiter++ ){
	
		//===== Set Matrix A & Vectro B (A*x = B) =====
		checkCudaErrors(cudaMemset(iga->csr.a, 0, sizeof(double)*iga->csr.nnz) );
		checkCudaErrors(cudaMemset(iga->csr.b, 0, sizeof(double)*iga->csr.num_row));		
		checkCudaErrors(cudaMemset(iga->csr.x, 0, sizeof(double)*iga->csr.num_row));
		checkCudaErrors(cudaMemset(iga->csr.mass_mat, 0, sizeof(double)*iga->csr.nnz) );

		setMatrix(iga, NRiter);
		cudaDeviceSynchronize();

		double residual = thrust_nrm2(iga->csr.b, iga->csr.num_row);

		//===== Solve =====
		#if defined (BICG)
			int iter = bicgstab(iga->csr.a, iga->csr.row_ptr, iga->csr.col_idx, iga->csr.x, iga->csr.b, iga->csr.nnz, iga->csr.num_row, MS_ITERMAX, 1e-6);
			// int iter = bicgstab_once(iga->csr.a, iga->csr.row_ptr, iga->csr.col_idx, iga->csr.x, iga->csr.b, iga->csr.nnz, iga->csr.num_row, MS_ITERMAX, 1e-6);
		#elif defined (CU)
			int iter = cusolver(iga->csr.a, iga->csr.row_ptr, iga->csr.col_idx, iga->csr.x, iga->csr.b, iga->csr.nnz, iga->csr.num_row, 100, 1e-6);	
		#endif
		cudaDeviceSynchronize();

		double du_norm = thrust_nrm2(iga->csr.x, iga->csr.num_row);
		flag = judge(NRiter, residual, du_norm, iter);
	
		//===== Judge convergence =====
		{
			dim3 grid, block;
			int all = iga->csr.num_row;
			block.x = THREAD;
			grid.x  = all/THREAD + MIN(1, all%THREAD);

			if(NRiter == 0){
				newmarkb_update_first<<<grid, block>>>(iga->ucp, iga->v, iga->a, iga->csr.x, all);
			}else{
				newmarkb_update<<<grid, block>>>(iga->ucp, iga->v, iga->a, iga->csr.x, all);
			}
		}

		if(flag == 1 && NRiter<NR_ITERMAX-1){ // Continue Newton-Raphson iteration	
			continue;
		}else{
			break;
		}
	}

	return flag;
}

__global__ void arrayAddGPU(double *val, const double *dval, const double coeff, const int all)
{
	int id = blockDim.x*blockIdx.x + threadIdx.x;
	if (id >= all) return;
	val[id] += coeff * dval[id];
}
void arrayAdd(double *val, const double *dval, const double coeff, const int all)
{
	dim3 dim_grid, dim_block;
	dim_block.x = THREAD;
	dim_grid.x = all/THREAD + MIN(1, all%THREAD);
	arrayAddGPU<<< dim_grid, dim_block >>>(val, dval, coeff, all);
}
__global__ void updateUcpGPU( double *valA, const double *valB, const int *pos, const int all)
{
	int idcpWorld = blockDim.x*blockIdx.x + threadIdx.x;
	if (idcpWorld >= all) return;

	int id = pos[idcpWorld];
	valA[id] = valB[idcpWorld];
}
void updateUcp(double *ucp, const double *val_dir, const int *pos_dir, const int nbc_dir)
{
	dim3 dim_grid, dim_block;
	int all     = nbc_dir;
	dim_block.x = THREAD;
	dim_grid.x  = all/THREAD + MIN(1, all%THREAD);
	updateUcpGPU<<< dim_grid, dim_block >>>(ucp, val_dir, pos_dir, all);
}

__global__ void judgesteadyGPU
(
	const double *ucp,
	const double *ucp_old,
	      float *steady_diff,
    const int     nn
)
{
	int id = blockDim.x*blockIdx.x + threadIdx.x;
	if (id >= nn) return;
    
    double dx, dy, dz;
    float tmp;

    dx = ucp[id       ] - ucp_old[id       ];
    dy = ucp[id +   nn] - ucp_old[id +   nn];
    dz = ucp[id + 2*nn] - ucp_old[id + 2*nn];

    tmp = (float)sqrt( dx*dx + dy*dy + dz*dz );
    atomicMax(steady_diff, tmp);

}

int judgeSteady(IGA *iga)
{
    dim3 dim_grid, dim_block;
	int all     = iga->nn;
	dim_block.x = THREAD;
	dim_grid.x  = all/THREAD + MIN(1, all%THREAD);
    *iga->steady_diff = -1.0; 
    judgesteadyGPU<<< dim_grid, dim_block >>>(iga->ucp, iga->ucp_old, iga->steady_diff, all);
    
    cudaDeviceSynchronize();

    printf(" steady error : %e\n", *iga->steady_diff);
    if( *iga->steady_diff < 1e-5 ) return 0;
    else return 1;
}
void checkFlagSteady(IGA *iga, double& time,double& old_time ,double& dt) {
        printf("Fg over Axial_goal, Fg_axial = %e\n", *iga->Fg_axial);
        printf("Fg over Cir_goal, Fg_circle = %e\n", *iga->Fg_circle);
        iga->flag_steady = judgeSteady(iga);
        printf("steady flag = %d\n", iga->flag_steady);
        old_time = time;
        if( iga->flag_steady == 0 ){ // acheved growth goal & steady
            if(iga->fg_constracted == iga->flag_steady_check) {
                iga->flag_steady_check += 1;
                printf("update_flag_steady, flag_steady_check = %d\n", iga->flag_steady_check);
            }
            printf("achieved steady, Fg_axial = %e, Fg_circuler = %e, steady_check = %d\n", *iga->Fg_axial, *iga->Fg_circle , iga->flag_steady_check);
            
            time += dt;
            printf("time updated 1\n");
            printf("time = %e\n", time);
            for(int i=0; i<NUM_GOAL; i++){
                if( i!=NUM_GOAL-1 && iga->circuler_check[i] == 1){
                    iga->logitudinal_check [i]   = 0;
                    iga->logitudinal_check [i+1] = 1;
                    iga->circuler_check[i]   = 0;
                    iga->circuler_check[i+1] = 1;
                    break;
                }
            }
            
        }
}
void handleGrowthPhase(IGA *iga, double& time,double& old_time ,double& dt,int phase, const char* message)
{
    checkFlagSteady(iga, time, old_time, dt);
    printf("fg_constracted = %d, fg_steady_check = %d\n", iga->fg_constracted, iga->flag_steady_check);
    if(iga->fg_constracted == phase && iga->flag_steady_check == phase+1){
        MemcpyDtoD(iga->Fg_constracted_old, iga->Fg, iga->nn*3);
        cpFg(iga, dt, time, old_time); 
        if(message) printf("%s\n", message);
        iga->fg_constracted += 1;
        printf("Fg_constracted_old updated fg_contracted = %d\n" , iga->fg_constracted);
    }
}
void structualAnalysis(IGA *iga, double& time,double& old_time ,double& dt)
{
    double Fg_axial_old = *iga->Fg_axial;
    double Fg_circle_old = *iga->Fg_circle;
    iga->flag_steady = 1;
	// ===== Update time-dependent parameters =====

    if(time != old_time){
        if(iga->fg_constracted == 1){
                updateGrowth_test(iga, 1.0*dt);
        }else if(iga->fg_constracted == 2){
                updateGrowth_test(iga, 1.0*dt);
                printf("secondUpdateGrowth \n");
        }else if(iga->fg_constracted == 3){
                updateGrowth_test(iga, 1.0*dt);
                printf("thirdUpdateGrowth \n");
        }else if(iga->fg_constracted == 4){
                updateGrowth_test(iga, 1.0*dt);
                printf("fourUpdateGrowth \n");
        }else if(iga->fg_constracted == 5){
                updateGrowth_test(iga, 1.0*dt);
                printf("fifthUpdateGrowth \n");
        }else if(iga->fg_constracted == 6){
                updateGrowth_test(iga, 1.0*dt);
                printf("sixthUpdateGrowth \n");
        }else if(iga->fg_constracted == 7){
                updateGrowth_test(iga, 1.0*dt);
                printf("sevenceUpdateGrowth \n");
        }else if(iga->fg_constracted == 8){
                updateGrowth_test(iga, 1.0*dt);
                printf("eighthUpdateGrowth \n");
                iga->stepEnd = 0;
        }else if(iga->fg_constracted == 9){
                updateGrowth_test(iga, 1.0*dt);
                printf("ninethUpdateGrowth \n");
        }else if(iga->fg_constracted == 10){
                updateGrowth_test(iga, 1.0*dt);
                printf("tenthUpdateGrowth \n");
        }
	if(iga->bc.nbc_neu>0) arrayAdd(iga->bc.val_neu, iga->bc.dval_neu, 1.0, iga->bc.nbc_neu); //update Neumann B.C.
	if(iga->bc.nbc_dir>0) arrayAdd(iga->bc.val_dir, iga->bc.dval_dir, 1.0, iga->bc.nbc_dir); //update Dirichlet B.C.
	if(iga->bc.nbc_dir>0) updateUcp(iga->ucp, iga->bc.val_dir, iga->bc.pos_dir, iga->bc.nbc_dir);
    }
	cudaDeviceSynchronize();
	
	// ===== Newton-Raphson method =====
	int flag = fullNewton(iga, time);

    printf("old_time = %e, time = %e\n", old_time, time);
	if(flag != 0){
        MemcpyDtoD(iga->bc.val_dir, iga->bc.val_dir_old, iga->bc.nbc_dir);
        MemcpyDtoD(iga->bc.val_neu,iga->bc.val_neu_old,iga->bc.nbc_neu);
        MemcpyDtoD(iga->ucp,        iga->ucp_old,     iga->csr.num_row);
        MemcpyDtoD(iga->Fg,         iga->Fg_old,      iga->nn*3);

        *iga->Fg_axial = Fg_axial_old;
        *iga->Fg_circle = Fg_circle_old;

        dt *= 0.5;
        time = old_time+dt;

		printf("Analaysis falied\n");        
        if(dt < 1e-8){ printf("Stop due to too small increment\n"); exit(0); }
	}else{

        for(int i=0; i<NUM_GOAL; i++){
            if(iga->logitudinal_check[i] == 1)  *iga->axial_goal = iga->logitudinal_goal[i];
            if(iga->circuler_check[i] == 1)  *iga->circle_goal = iga->circuler_goal[i];
        }
        printf("Fg_axial:%e, axial_goal:%e\n",  *iga->Fg_axial, *iga->axial_goal);
        printf("Fg_circle:%e, circle_goal:%e\n", *iga->Fg_circle, *iga->circle_goal);
        printf("time updated 0\n");

        if(iga->fg_constracted == 1 && *iga->Fg_axial >= *iga->axial_goal - 1e-8){
            handleGrowthPhase(iga, time, old_time, dt, 1, "path the first growth goal"); 
        }
       else if(iga->fg_constracted == 2 && *iga->Fg_axial >= *iga->axial_goal - 1e-8 ){
            handleGrowthPhase(iga, time, old_time, dt, 2, "path the second growth goal"); 
        }
       else if(iga->fg_constracted == 3 && *iga->Fg_axial >= *iga->axial_goal - 1e-8){
            handleGrowthPhase(iga, time, old_time, dt, 3, "path the third growth goal"); 
        }
       else if(iga->fg_constracted == 4 && *iga->Fg_axial >= *iga->axial_goal - 1e-8 ){
            handleGrowthPhase(iga, time, old_time, dt, 4, "path the fourth growth goal"); 
        }
       else if(iga->fg_constracted == 5 && *iga->Fg_axial >= *iga->axial_goal - 1e-8){
            handleGrowthPhase(iga, time, old_time, dt, 5, "path the fifth growth goal"); 
        }
       else if(iga->fg_constracted == 6 && *iga->Fg_axial >= *iga->axial_goal - 1e-8 ){
            handleGrowthPhase(iga, time, old_time, dt, 6, "path the sixth growth goal"); 
        }
       else if(iga->fg_constracted == 7 && *iga->Fg_axial >= *iga->axial_goal - 1e-8){
            handleGrowthPhase(iga, time, old_time, dt, 7, "path the seventh growth goal"); 
        }
       else if(iga->fg_constracted == 8 && *iga->Fg_axial >= *iga->axial_goal - 1e-8 ){
            handleGrowthPhase(iga, time, old_time, dt, 8, "path the eigth growth goal"); 
        }
       else if(iga->fg_constracted == 9 && *iga->Fg_axial >= *iga->axial_goal - 1e-8){
            handleGrowthPhase(iga, time, old_time, dt, 9, "path the nineth growth goal"); 
        }
       else if(iga->fg_constracted == 10 && *iga->Fg_axial >= *iga->axial_goal - 1e-8 ){
            handleGrowthPhase(iga, time, old_time, dt, 10, "path the tenth growth goal"); 
        }
       else if(iga->fg_constracted == 11 && *iga->Fg_axial >= *iga->axial_goal - 1e-8){
            handleGrowthPhase(iga, time, old_time, dt, 11, "path the nineth growth goal"); 
        }
       else if(iga->fg_constracted == 12 && *iga->Fg_axial >= *iga->axial_goal - 1e-8){
            handleGrowthPhase(iga, time, old_time, dt, 12, "path the nineth growth goal"); 
            iga->stepEnd = 0;
        }
        else {
                old_time = time;
                time +=dt;
                printf("time update 2\n");
        }

        MemcpyDtoD(iga->ucp_old,     iga->ucp,        iga->csr.num_row);
        MemcpyDtoD(iga->bc.val_dir_old, iga->bc.val_dir, iga->bc.nbc_dir);
        MemcpyDtoD(iga->bc.val_neu_old, iga->bc.val_neu, iga->bc.nbc_neu);
        MemcpyDtoD(iga->Fg_old, iga->Fg, iga->nn*3);
    }


}
