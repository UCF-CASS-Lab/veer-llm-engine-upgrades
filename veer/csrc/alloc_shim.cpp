// PyTorch pluggable-allocator shim: forwards malloc/free to Python callbacks set by veer.client.
// Only Python.h is needed (no CUDA headers): cudaStream_t is passed through as an opaque pointer.
// Signatures follow torch/csrc/cuda/CUDAPluggableAllocator.h (torch 2.13).
#include <Python.h>
#include <sys/types.h>

static PyObject* g_malloc = nullptr;
static PyObject* g_free = nullptr;

extern "C" void* veer_malloc(ssize_t size, int device, void* stream) {
  PyGILState_STATE gil = PyGILState_Ensure();
  void* ptr = nullptr;
  PyObject* r = PyObject_CallFunction(g_malloc, "nin", (Py_ssize_t)size, device, (Py_ssize_t)stream);
  if (r) {
    ptr = PyLong_AsVoidPtr(r);
    Py_DECREF(r);
  }
  if (PyErr_Occurred()) {  // fail loudly; a null pointer makes PyTorch raise out-of-memory
    PyErr_Print();
    ptr = nullptr;
  }
  PyGILState_Release(gil);
  return ptr;
}

extern "C" void veer_free(void* ptr, size_t size, int device, void* stream) {
  PyGILState_STATE gil = PyGILState_Ensure();
  PyObject* r = PyObject_CallFunction(g_free, "Nnin", PyLong_FromVoidPtr(ptr), (Py_ssize_t)size, device,
                                      (Py_ssize_t)stream);
  Py_XDECREF(r);
  if (PyErr_Occurred()) PyErr_Print();
  PyGILState_Release(gil);
}

static PyObject* set_callbacks(PyObject*, PyObject* args) {
  PyObject *m, *f;
  if (!PyArg_ParseTuple(args, "OO", &m, &f)) return nullptr;
  Py_XDECREF(g_malloc);
  Py_XDECREF(g_free);
  Py_INCREF(m);
  Py_INCREF(f);
  g_malloc = m;
  g_free = f;
  Py_RETURN_NONE;
}

static PyMethodDef methods[] = {{"set_callbacks", set_callbacks, METH_VARARGS, "set malloc and free callbacks"},
                                {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "veer_alloc_shim", nullptr, -1, methods};

PyMODINIT_FUNC PyInit_veer_alloc_shim(void) { return PyModule_Create(&module); }
