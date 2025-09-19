#include <cuda.h>
#include <helper_cuda.h>
#include <helper_functions.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mydef.h"
//==========bool if true start newInitialize ==============================
// bool flagMovingPoint = true;

int main(int argc, char **argv)
{
  Domain cdo;
  IGA iga;

  cdo.device = DEV;
  srice_device(argc, argv, &cdo);
  GPU_Init(cdo.device);

//   StopWatchInterface *timer[2] = {NULL};
//   for (int i = 0; i < 2; i++) {
//     sdkCreateTimer(&timer[i]);
//   }

  Initialize(&cdo, &iga);
  cudaDeviceSynchronize();
  Output(&cdo, &iga);
 
  cdo.iter++;
  cdo.old_time = cdo.time-cdo.dt;
  cdo.time += cdo.dt;
  for (; cdo.iter <= cdo.itermax; cdo.iter++) {

    printf("\niter : %d, time : %e, dt: %e\n", cdo.iter, cdo.time ,cdo.dt);
    // sdkStartTimer(&timer[0]);
    structualAnalysis(&iga, cdo.time, cdo.old_time ,cdo.dt);
    cudaDeviceSynchronize();
    // sdkStopTimer(&timer[0]);

    if (iga.flag_steady == 0) {
      printf("Output\n");
      Output(&cdo, &iga);
      cudaDeviceSynchronize();
    //   sdkStopTimer(&timer[1]);
    printf("stedEnd : %d\n", iga.stepEnd);
    if(iga.flag_steady == 0 && iga.stepEnd == 0){
      printf("Output done\n");
      exit(0);
    }
    }

    // for (int i = 0; i < 2; i++) {
    //   double time = sdkGetTimerValue(&timer[i]) * 1e-3;
    //   printf("Time %d: %f [sec] \n", i, time);
    //   sdkResetTimer(&timer[i]);
    // }
  }

  return 0;
}
