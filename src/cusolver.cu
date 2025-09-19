#include <stdio.h>
#include <stdlib.h> 
#include <math.h>
#include <string.h>
#include <cuda.h>
#include <helper_cuda.h>
#include <helper_functions.h>
// #include <cublas_v2.h>
#include <cusparse_v2.h>
#include <cusolverSp.h>

#include "malloc.h"
#define THREAD 128

int cusolver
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
  static bool is_firststep = true;

  static cusolverSpHandle_t handle;
  static cusparseMatDescr_t descr;
  int singularity;

  if (is_firststep) {
    cusolverStatus_t st = cusolverSpCreate(&handle);
    cusparseCreateMatDescr(&descr);
    cusparseStatus_t st_sp = cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL);
    is_firststep = false;
  }

  cusolverStatus_t status = cusolverSpDcsrlsvqr(handle, numRow, nnz, descr, value, ptr, idx, r, tol, 0, x, &singularity);
  // cusolverStatus_t status = cusolverSpDcsrlsvchol(handle, numRow, nnz, descr, value, ptr, idx, r, tol, 0, x, &singularity);
  //printf("%d\n", status);
  return singularity;
}
