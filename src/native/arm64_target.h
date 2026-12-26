/* Compiles what follows with the ARMv8 AES and PMULL instructions, up to
   arm64_target_end.h. Only the functions in between may contain them: they run
   once the CPU is known to have them, and the rest of the library runs on any
   ARMv8 CPU. */

#include <arm_neon.h>

#if defined (__clang__)
# pragma clang attribute push (__attribute__ ((target ("aes"))), apply_to = function)
#else
# pragma GCC push_options
# pragma GCC target ("+crypto")
#endif
