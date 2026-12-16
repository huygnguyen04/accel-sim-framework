// LD_PRELOAD shim for tracing LAMMPS with NVBit (lmp_trace.sh).
// NVBit checks for its helpers with system("which nvdisasm > /dev/null"). Inside lmp,
// Open MPI 5 / PMIx progress threads appear to reap child processes, so system() and
// pclose() lose the child's status and return -1 (ECHILD), and NVBit reports
// "nvdisasm not found on PATH" even though it is there. This shim answers "which X"
// itself (stat + PATH search) and maps an ECHILD result to success. Every intervention
// is logged to stderr with a [sysshim] prefix.
// Build: gcc -shared -fPIC -O2 -o sysshim.so sysshim.c -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int exe_ok(const char *p) {
  struct stat st;
  return stat(p, &st) == 0 && S_ISREG(st.st_mode) && access(p, X_OK) == 0;
}

static int which_ok(const char *name) {
  if (strchr(name, '/')) return exe_ok(name);
  const char *path = getenv("PATH");
  if (!path) return 0;
  char buf[4096];
  const char *s = path;
  for (;;) {
    const char *e = strchr(s, ':');
    size_t n = e ? (size_t)(e - s) : strlen(s);
    if (n && n + strlen(name) + 2 < sizeof buf) {
      memcpy(buf, s, n);
      buf[n] = '/';
      strcpy(buf + n + 1, name);
      if (exe_ok(buf)) return 1;
    }
    if (!e) break;
    s = e + 1;
  }
  return 0;
}

int system(const char *cmd) {
  static int (*real)(const char *) = 0;
  if (!real) real = (int (*)(const char *))dlsym(RTLD_NEXT, "system");
  if (cmd && strncmp(cmd, "which ", 6) == 0) {
    char name[2048];
    if (sscanf(cmd + 6, "%2047s", name) == 1) {
      int ok = which_ok(name);
      fprintf(stderr, "[sysshim] system(\"%s\") -> %s\n", cmd, ok ? "found" : "missing");
      return ok ? 0 : 256;
    }
  }
  int r = real(cmd);
  fprintf(stderr, "[sysshim] system(\"%s\") -> %d errno=%d\n", cmd, r, r == -1 ? errno : 0);
  if (r == -1 && errno == ECHILD) {
    fprintf(stderr, "[sysshim] system(\"%s\") lost child status (ECHILD) -> 0\n", cmd);
    return 0;
  }
  return r;
}

FILE *popen(const char *cmd, const char *mode) {
  static FILE *(*real)(const char *, const char *) = 0;
  if (!real) real = (FILE * (*)(const char *, const char *)) dlsym(RTLD_NEXT, "popen");
  FILE *f = real(cmd, mode);
  int e = errno;
  fprintf(stderr, "[sysshim] popen(\"%s\", \"%s\") -> %p errno=%d\n", cmd, mode, (void *)f, f ? 0 : e);
  errno = e;
  return f;
}

int pclose(FILE *f) {
  static int (*real)(FILE *) = 0;
  if (!real) real = (int (*)(FILE *))dlsym(RTLD_NEXT, "pclose");
  int r = real(f);
  int e = errno;
  fprintf(stderr, "[sysshim] pclose -> %d errno=%d\n", r, r == -1 ? e : 0);
  if (r == -1 && e == ECHILD) {
    fprintf(stderr, "[sysshim] pclose lost child status (ECHILD) -> 0\n");
    return 0;
  }
  errno = e;
  return r;
}
