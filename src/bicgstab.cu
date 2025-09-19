#include <stdio.h>
#include <stdlib.h> 
#include <math.h>
#include <string.h>
#include <cuda.h>
#include <helper_cuda.h>
#include <helper_functions.h>
#include <cublas_v2.h>
#include <cusparse_v2.h>
#include <cuda_runtime_api.h>

#include "malloc.h"
#define THREAD 128


__global__ void scaling_GPU
(
  const int n, 
  const int nnz, 
  const int *row_ptr, 
  const int *col_idx, 
  double *a, 
  double *b
)
{
  const int row = blockDim.x*blockIdx.x + threadIdx.x; 
  if (row >= n) return;

  double a_inv = 1.0;
  const int start = row_ptr[row];
  const int end = row_ptr[row+1];

  for (int ia = start; ia < end; ia++){

    if(col_idx[ia]==row){
      a_inv = a[ia];
      break;
    }
  }

  for (int ia = start; ia < end; ia++){
    a[ia] /= a_inv;
  }
  b[row] /= a_inv;  
}
void scaling
(
  const int n, 
  const int nnz, 
  const int *row_ptr, 
  const int *col_idx, 
  double *a, 
  double *b
)
{
  dim3 dim_grid, dim_block;
  dim_block.x = THREAD;
  dim_grid.x = n/THREAD + MIN(1, n%THREAD);

  scaling_GPU<<< dim_grid, dim_block >>>(n, nnz, row_ptr, col_idx, a, b);
}


template<typename T>
__global__ void csrMV_GPU(
    const T      *value, 
    const int    *ptr, 
    const int    *idx, 
    const T      *x,
          T      *r, 
    const double alpha,
    const double beta,
    const int    n,
    const int    all
)
{
  int row = blockDim.x*blockIdx.x + threadIdx.x; 
  if (row >= all) return;
  int start = ptr[row];
  int end = ptr[row+1];
  double val = 0;
  for (int j = start; j < end; j++) {
    int col = idx[j];
    val += value[j]*x[col];
  }
  r[row] = alpha*val + beta*r[row];
}

// r = alpha*Ax + beta*r
template<typename T>
void csrMV(int n, int nnz, double alpha, const T *value, const int *ptr, const int *idx, const T *x, double beta, T *r)
{
  dim3 dim_grid, dim_block;
	int all = n;
  dim_block.x = THREAD;
  dim_grid.x = all/THREAD + MIN(1, all%THREAD);

  csrMV_GPU<<< dim_grid, dim_block >>>(value, ptr, idx, x, r, alpha, beta, n, all);
}

int bicgstab
//==========================================================
//
//
//
(
    double    *value,
    int       *ptr,
    int       *idx,
    double    *x,
    double    *r,
    int       nnz,
    int       numRow,
    int       imax,
    double    tol
)
//----------------------------------------------------------
{
  int iter = 0, n = numRow;
  double err = 0.0;
  double bnrm2 = 0.0, r_dot_ra, r_dot_ra_old, a, b, alpha, beta, omega = 1.0;
  static cublasHandle_t handle_bl;
  // static cusparseHandle_t handle_sp;
  // static cusparseMatDescr_t descr;
  // static cusparseOperation_t trans = CUSPARSE_OPERATION_NON_TRANSPOSE;

  static double *ra, *p, *t, *v;
  static bool is_firststep = true;

  if (is_firststep == true) {
    MallocDevice(&ra, n);
    MallocDevice(&p, n);
    MallocDevice(&t, n);
    MallocDevice(&v, n);
    cublasCreate(&handle_bl);
    // cusparseCreate(&handle_sp);
    // cusparseCreateMatDescr(&descr);
    // cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL);
    // cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO);
    is_firststep = false;
  }
  
  checkCudaErrors(cudaMemset(ra, 0, sizeof(double)*n));
  checkCudaErrors(cudaMemset( p, 0, sizeof(double)*n));
  checkCudaErrors(cudaMemset( t, 0, sizeof(double)*n));
  checkCudaErrors(cudaMemset( v, 0, sizeof(double)*n));

  scaling(n, nnz, ptr, idx, value, r);

  cublasDnrm2(handle_bl, n, r, 1, &bnrm2);

  // r = r - A*x
  a = -1.0; b = 1.0;
  csrMV(n, nnz, a, value, ptr, idx, x, b, r);
  // cusparseDcsrmv(handle_sp, trans, numRow, n, nnz, &a, descr, value, ptr, idx, x, &b, r);   
  cublasDnrm2(handle_bl, n, r, 1, &err);
  err = err/bnrm2;

  if (err < tol){
    return 0;
  }
  // ra = r
  // p = r
  cublasDcopy(handle_bl, n, r, 1, ra, 1);
  cublasDcopy(handle_bl, n, r, 1, p, 1);

  while (iter < imax) {
    r_dot_ra_old = r_dot_ra;
    cublasDdot(handle_bl, n, ra, 1, r, 1, &r_dot_ra);
  
    if (r_dot_ra == 0.0) {
      break;
    }
  
    if (iter > 0) {
      // beta = <r_new, ra>/<r_old, ra> * (alpha/omega)
      beta = (r_dot_ra/r_dot_ra_old)*(alpha/omega);

      // p = r + beta*(p - omega*v)
      a = -omega;
      b = 1.0;
      cublasDaxpy(handle_bl, n, &a, v, 1, p, 1);  // p = p - omega*v
      cublasDscal(handle_bl, n, &beta, p, 1);     // p = beta*p
      cublasDaxpy(handle_bl, n, &b, r, 1, p, 1);  // p = r + p
    }

    a = 1.0; b = 0.0;
    csrMV(n, nnz, a, value, ptr, idx, p, b, v); // v = A*p
    //cusparseDcsrmv(handle_sp, trans, numRow, n, nnz, &a, descr, value, ptr, idx, p, &b, v);

    // alpha = <r, ra>/<v, ra>
    cublasDdot(handle_bl, n, v, 1, ra, 1, &a); // a = <v, ra>
    alpha = r_dot_ra/a;
    a = -alpha;
    cublasDaxpy(handle_bl, n, &a, v, 1, r, 1); // r = -alpha*v + r

    // t = A*r
    // omega = <r, t>/<t, t>
    // x = x + alpha*p + omega*r
    // r = r - omega*t
    a = 1.0; b = 0.0;
    csrMV(n, nnz, a, value, ptr, idx, r, b, t);
    //cusparseDcsrmv(handle_sp, trans, numRow, n, nnz, &a, descr, value, ptr, idx, r, &b, t); 
    cublasDdot(handle_bl, n, r, 1, t, 1, &a); // a = <r, t>
    cublasDdot(handle_bl, n, t, 1, t, 1, &b); // b = <t, t>
    omega = a/b;
    cublasDaxpy(handle_bl, n, &alpha, p, 1, x, 1); // x = alpha*p + x
    cublasDaxpy(handle_bl, n, &omega, r, 1, x, 1); // x = omega*r + x
    a = -omega;
    cublasDaxpy(handle_bl, n, &a, t, 1, r, 1); // r = -omega*t + r

    // residual
    err = 0.0;
    cublasDnrm2(handle_bl, n, r, 1, &err);
    err = err/bnrm2;
    if (isnan(err)) {    
    //  printf("LOOP : %d\t Residual: %e %e %e\n", iter, err, alpha, omega);
    //  exit(1);
      break;
    }
    if (err < tol){
      break;
    }
    iter ++;
  }
  // printf("Bicg loop: %d, Err: %e, Brnm: %e, ", iter, err, bnrm2);
  return iter;
}

int bicgstab_once
//==========================================================
//
//
//
(
    double    *value,
    int       *ptr,
    int       *idx,
    double    *x,
    double    *r,
    int       nnz,
    int       numRow,
    int       imax,
    double    tol
)
//----------------------------------------------------------
{
  int iter = 0, n = numRow;
  double err = 0.0;
  double bnrm2 = 0.0, r_dot_ra, r_dot_ra_old, a, b, alpha, beta, omega = 1.0;
  cublasHandle_t handle_bl;
  // static cusparseHandle_t handle_sp;
  // static cusparseMatDescr_t descr;
  // static cusparseOperation_t trans = CUSPARSE_OPERATION_NON_TRANSPOSE;

  double *ra, *p, *t, *v;

  MallocDevice(&ra, n);
  MallocDevice(&p, n);
  MallocDevice(&t, n);
  MallocDevice(&v, n);
  cublasCreate(&handle_bl);
  // cusparseCreate(&handle_sp);
  // cusparseCreateMatDescr(&descr);
  // cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL);
  // cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO);
  
  checkCudaErrors(cudaMemset(ra, 0, sizeof(double)*n));
  checkCudaErrors(cudaMemset( p, 0, sizeof(double)*n));
  checkCudaErrors(cudaMemset( t, 0, sizeof(double)*n));
  checkCudaErrors(cudaMemset( v, 0, sizeof(double)*n));

  scaling(n, nnz, ptr, idx, value, r);

  cublasDnrm2(handle_bl, n, r, 1, &bnrm2);

  // r = r - A*x
  a = -1.0; b = 1.0;
  csrMV(n, nnz, a, value, ptr, idx, x, b, r);
  // cusparseDcsrmv(handle_sp, trans, numRow, n, nnz, &a, descr, value, ptr, idx, x, &b, r);   
  cublasDnrm2(handle_bl, n, r, 1, &err);
  err = err/bnrm2;

  if (err < tol){
    printf("bicg: already converged | ");
    cudaFree(ra);
    cudaFree(p);
    cudaFree(t);
    cudaFree(v);
    cublasDestroy(handle_bl);
    return 0;
  }
  // ra = r
  // p = r
  cublasDcopy(handle_bl, n, r, 1, ra, 1);
  cublasDcopy(handle_bl, n, r, 1, p, 1);

  while (iter < imax) {
    r_dot_ra_old = r_dot_ra;
    cublasDdot(handle_bl, n, ra, 1, r, 1, &r_dot_ra);
  
    if (r_dot_ra == 0.0) {
      checkCudaErrors(cudaMemset(ra, 0, sizeof(double)*n));
      checkCudaErrors(cudaMemset( p, 0, sizeof(double)*n));
      checkCudaErrors(cudaMemset( t, 0, sizeof(double)*n));
      checkCudaErrors(cudaMemset( v, 0, sizeof(double)*n));
      csrMV(n, nnz, a, value, ptr, idx, x, b, r);
      cublasDcopy(handle_bl, n, r, 1, ra, 1);
      cublasDcopy(handle_bl, n, r, 1, p, 1);
      r_dot_ra_old = r_dot_ra;
      cublasDdot(handle_bl, n, ra, 1, r, 1, &r_dot_ra);
      omega = 1.0;
      printf("bicg Mat err | ");
      // break;
    }
  
    if (iter > 0) {
      // beta = <r_new, ra>/<r_old, ra> * (alpha/omega)
      beta = (r_dot_ra/r_dot_ra_old)*(alpha/omega);

      // p = r + beta*(p - omega*v)
      a = -omega;
      b = 1.0;
      cublasDaxpy(handle_bl, n, &a, v, 1, p, 1);  // p = p - omega*v
      cublasDscal(handle_bl, n, &beta, p, 1);     // p = beta*p
      cublasDaxpy(handle_bl, n, &b, r, 1, p, 1);  // p = r + p
    }

    a = 1.0; b = 0.0;
    csrMV(n, nnz, a, value, ptr, idx, p, b, v); // v = A*p
    //cusparseDcsrmv(handle_sp, trans, numRow, n, nnz, &a, descr, value, ptr, idx, p, &b, v);

    // alpha = <r, ra>/<v, ra>
    cublasDdot(handle_bl, n, v, 1, ra, 1, &a); // a = <v, ra>
    alpha = r_dot_ra/a;
    a = -alpha;
    cublasDaxpy(handle_bl, n, &a, v, 1, r, 1); // r = -alpha*v + r

    // t = A*r
    // omega = <r, t>/<t, t>
    // x = x + alpha*p + omega*r
    // r = r - omega*t
    a = 1.0; b = 0.0;
    csrMV(n, nnz, a, value, ptr, idx, r, b, t);
    //cusparseDcsrmv(handle_sp, trans, numRow, n, nnz, &a, descr, value, ptr, idx, r, &b, t); 
    cublasDdot(handle_bl, n, r, 1, t, 1, &a); // a = <r, t>
    cublasDdot(handle_bl, n, t, 1, t, 1, &b); // b = <t, t>
    omega = a/b;
    cublasDaxpy(handle_bl, n, &alpha, p, 1, x, 1); // x = alpha*p + x
    cublasDaxpy(handle_bl, n, &omega, r, 1, x, 1); // x = omega*r + x
    a = -omega;
    cublasDaxpy(handle_bl, n, &a, t, 1, r, 1); // r = -omega*t + r

    // residual
    err = 0.0;
    cublasDnrm2(handle_bl, n, r, 1, &err);
    err = err/bnrm2;
    if (isnan(err)) {    
      printf("bicg: nan detected | ");
    //  printf("LOOP : %d\t Residual: %e %e %e\n", iter, err, alpha, omega);
    //  exit(1);
      break;
    }
    if (err < tol){
      printf("bicg: converged | ");
      break;
    }
    iter ++;
  }
  printf("LOOP: %d, Err: %e, Brnm: %e, ", iter, err, bnrm2);

  cudaFree(ra);
  cudaFree(p);
  cudaFree(t);
  cudaFree(v);
  cublasDestroy(handle_bl);
  // cusparseDestroy(handle_sp);
  // cusparseDestroyMatDescr(descr);

  // printf("LOOP : %d\t Residual: %e\n", iter, err);
  return iter;
}