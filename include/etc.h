#pragma once

void srice_device (int argc, char **argv, Domain  *cdo); // for BFSL Cluster
void GPU_Init (int device);
double getETime();
void PrintTIme(double start, double end, char *str);

template <typename T>
__device__ __host__ T triLinearInterpolation(double x, double y, double z, 
    double xm, double xp, double ym, double yp, double zm, double zp, 
    T f000, T f100, T f010, T f110, T f001, T f101, T f011, T f111)
{
  double s = (x - xm)/(xp - xm);
  double t = (y - ym)/(yp - ym);
  double r = (z - zm)/(zp - zm);

  return (1.0 - r)*((1.0 - s)*(1.0 - t)*f000 + s*(1.0 - t)*f100 + (1.0 - s)*t*f010 + s*t*f110)
         + r*((1.0 - s)*(1.0 - t)*f001 + s*(1.0 - t)*f101 + (1.0 - s)*t*f011 + s*t*f111);
}
