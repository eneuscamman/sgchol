/* xerbla.f -- translated by f2c (version 20061008).
               and lightly modified to work in the limited_blas library.

   See original f2c translation at:

		https://www.netlib.org/clapack
*/

#include <stdio.h>
#include "lb_typedefs.h"

int modified_xerbla(char *srname, integer *info)
{

/*  -- LAPACK auxiliary routine (preliminary version) -- */
/*     Univ. of Tennessee, Univ. of California Berkeley and NAG Ltd.. */
/*     November 2006 */

/*     .. Scalar Arguments .. */
/*     .. */

/*  Purpose */
/*  ======= */

/*  XERBLA  is an error handler for the LAPACK routines. */
/*  It is called by an LAPACK routine if an input parameter has an */
/*  invalid value.  A message is printed and execution stops. */

/*  Installers may consider modifying the STOP statement in order to */
/*  call system-specific exception-handling facilities. */

/*  Arguments */
/*  ========= */

/*  SRNAME  (input) CHARACTER*(*) */
/*          The name of the routine which called XERBLA. */

/*  INFO    (input) INTEGER */
/*          The position of the invalid parameter in the parameter list */
/*          of the calling routine. */

/* ===================================================================== */

/*     .. Intrinsic Functions .. */
/*     .. */
/*     .. Executable Statements .. */

int info_int = *info;
printf("** On entry to %6s, parameter number %2i had an illegal value\n",
	   srname, info_int);
fflush(stdout);

/*     End of XERBLA */

    return 0;
} /* xerbla_ */
