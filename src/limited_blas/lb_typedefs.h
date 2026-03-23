#ifndef SGCHOL_LIMITED_BLAS_TYPEDEFS_H
#define SGCHOL_LIMITED_BLAS_TYPEDEFS_H

#ifdef __cplusplus  
extern "C" {  
#endif

typedef long int integer;
typedef unsigned long int uinteger;
typedef char *address;
typedef short int shortint;
typedef float real;
typedef double doublereal;
typedef struct { real r, i; } complex;
typedef struct { doublereal r, i; } doublecomplex;
typedef long int logical;
typedef short int shortlogical;
typedef char logical1;
typedef char integer1;

#ifdef __cplusplus  
}
#endif

#endif