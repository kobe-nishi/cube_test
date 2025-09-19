#pragma once
int bicgstab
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
);
int bicgstab_once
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
);


int cusolver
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
);
