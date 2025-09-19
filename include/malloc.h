#pragma once

template <typename T >
//===============================================================
void MallocManaged(T **f, size_t size ){

  cudaError_t errCode = cudaMallocManaged((void**)f, sizeof(T)*size);
  if (errCode != cudaSuccess) {
    printf(" malloc device error! %s\n", cudaGetErrorString(errCode));
    exit(1);
  }
  checkCudaErrors(cudaMemset((*f), 0, sizeof(T)*size));  
}
//---------------------------------------------------------------
//
template <typename T>
void MallocHost (T **f, uint size)
//===============================================================
{
  (*f) = (T *)calloc(size, sizeof(T)); 
  if (*f == NULL) {
    printf("MALLOC HOST ERROR\n");
    exit(1);
  }
};
//---------------------------------------------------------------
//
template <typename T> 
void MallocDevice (T **f, uint size)
//===============================================================
{
//  checkCudaErrors(cudaMalloc((void**)f), sizeof(T)*size);
  cudaError_t errCode = cudaMalloc((void**)f, sizeof(T)*size);
  if (errCode != cudaSuccess) {
    printf(" malloc device error! %s\n", cudaGetErrorString(errCode));
    exit(1);
  }
  checkCudaErrors(cudaMemset((*f), 0, sizeof(T)*size));
};
//---------------------------------------------------------------
template <typename T>
void MemcpyHtoD (T *f_dev, T *f_host, uint size)
//===============================================================
{
  checkCudaErrors(cudaMemcpy(f_dev, f_host, sizeof(T)*size, cudaMemcpyHostToDevice));
}
//---------------------------------------------------------------
template <typename T>
void MemcpyDtoH (T *f_dev, T *f_host, uint size)
//===============================================================
{
  checkCudaErrors(cudaMemcpy(f_host, f_dev, sizeof(T)*size, cudaMemcpyDeviceToHost));
}
//---------------------------------------------------------------

template <typename T>
void MemcpyDtoD (T *f_to, T *f_from, uint size)
//===============================================================
{
  checkCudaErrors(cudaMemcpy(f_to, f_from, sizeof(T)*size, cudaMemcpyDeviceToDevice));
}
//---------------------------------------------------------------

#include "mymalloc.h"
