#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>
#include <helper_cuda.h>
#include <sys/time.h>

#include "mydef.h"

void srice_device
// ====================================================================
//
// purpose    :  get device number  
//
// date       :  June 19, 2011
// programmer :  Daiki MATSUNAGA
// place      :  YAMAGUCHI Lab, Tohoku University
//
(
    int     argc,
    char    **argv,
    Domain  *cdo         /* computational constant                    */
)
// --------------------------------------------------------------------
{
    int     i = 1;
    cdo->restart = false;
    cdo->device = DEV;
    //printf("%d %s %s\n", argc, argv[0], argv[1]);
    while(argc > 1){
        if(strncmp(argv[i], "-restart", 8) == 0){
            cdo->restart = true;
            argc -= 1;
            i    += 1;
        }
        else if(strncmp(argv[i], "-cuda_set_device", 15) == 0){
            cdo->device = atoi(argv[i + 1]); 
            argc -= 2;
            i    += 2;
        }
    }
}

void GPU_Init (int device)
//===============================================================
{
  int dev;
  cudaDeviceProp prop;
  cudaSetDevice(device);
  cudaGetDevice(&dev);
  cudaGetDeviceProperties(&prop, dev);

  if (prop.major == 9999 && prop.minor == 9999) {
    printf(" GPU INITIALIZE ERROR \n");
    exit(1);
  }

  printf("=================================\n");
  printf("    GPU Information\n");   
  printf("    Device Number : %d\n", device);
  printf("    Device Name   : %s\n", prop.name);
  printf("=================================\n");
  printf("\n");
}
//---------------------------------------------------------------


//==================================
