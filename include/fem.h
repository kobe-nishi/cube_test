#pragma once

void structualAnalysis(IGA *, double&, double&, double&);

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
);

__host__ __device__ inline double inner_product_3(const double *vec1, const double *vec2)
{
	double tmp = vec1[0]*vec2[0] + vec1[1]*vec2[1] + vec1[2]*vec2[2];
	return tmp;
}
__host__ __device__ inline double inner_product_4(const double *vec1, const double *vec2)
{
	double tmp = vec1[0]*vec2[0] + vec1[1]*vec2[1] + vec1[2]*vec2[2] + vec1[3]*vec2[3];
	return tmp;
}
__host__ __device__ inline double determinant_3x3(const double *A)
{
	double detA = A[0]*( A[4]*A[8] - A[7]*A[5] )
        		+ A[1]*( A[5]*A[6] - A[3]*A[8] )
        		+ A[2]*( A[7]*A[3] - A[4]*A[6] );
	return detA;
}
__host__ __device__ inline double determinant_2x2(const double *Amat)
{
	double detA = Amat[0]*Amat[3] - Amat[1]*Amat[2];
	return detA;
}
