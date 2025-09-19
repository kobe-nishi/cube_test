#pragma once
/*----- time manegement -----*/
#define ENDTIME 10
#define DT 1e-4
#define OUTPUT_INTERVAL 100

/*----- spatial resolution -----*/
#define GN 3   /*  number of gauss point   */
#define DIV 2 /*  output mesh resolution  */

/*----- volume (solid) material properties -----*/
#define NEOHOOK_VOLUME
#define YOUNGS_MODULUS 1
#define POISSONS_RATIO 0.49
#define BETA_FIBER 1.0

/*----- Newton-Raphson method -----*/
/* please choose full-Newton-Raphson or LBFGS (quasi-Newton-Raphson) */
#define FULL_NEWTON_RAPHSON
#define NR_ITERMAX 1000 /* Max iteration of Newton-Raphson Method */
#define MS_ITERMAX 100000 /* Max iteration of Matrix Solver  */
#define TOL0 1e-9      /* tolerance     */
#define TOL  1e-9

/*----- Newmark-beta -----*/
#define BETA 0.25
#define GAMMA 0.5
#define RHO 0.0
#define VISCOSITY 0.01

/*----- newParames -----*/
// #define PART_CIRCLE_GROWTH
// #define PART_AXIAL_GROWTH

// #define CIRCULE_GROWTH
// #define AXIAL_GROWTH

#define GROWTH_RATE 1
#define NUM_GOAL 10

// #define PART_START 0.2
// #define PART_RANGE 0.6
// #define PART_START_AXIAL 0.0
// #define PART_RANGE_AXIAL 1.0

#define TEST_GROWTH
#define TEST_GROWTH_SIEDE
#define PART_TEST_GROWTH
#define PART_TEST_GROWTH_SIDE