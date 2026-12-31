// CPython ASCII block scanner. All file handling and decoding stay in Python.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>

static int space(unsigned char c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32);
}

static int emit(PyObject *out, const char *name, Py_ssize_t n,
                const char *body, Py_ssize_t used) {
    if (!name && !used) return 0;
    PyObject *key = name ? PyUnicode_FromStringAndSize(name, n) : Py_NewRef(Py_None);
    if (!key) return -1;
    PyObject *value = body ? PyUnicode_FromStringAndSize(body, used)
                           : PyLong_FromSsize_t(used);
    if (!value) {
        Py_DECREF(key);
        return -1;
    }
    PyObject *pair = PyTuple_Pack(2, key, value);
    Py_DECREF(key);
    Py_DECREF(value);
    if (!pair) return -1;
    int rc = PyList_Append(out, pair);
    Py_DECREF(pair);
    return rc;
}

// Each block ends at a line boundary. An initial (None, value) continues
// the previous record. Return None to delegate uncommon text to Python.
static PyObject *scan(PyObject *self, PyObject *args) {
    PyObject *text;
    int indented, splitlines, lengths;
    if (!PyArg_ParseTuple(args, "Uppp", &text, &indented, &splitlines, &lengths))
        return NULL;
    if (!PyUnicode_IS_ASCII(text)) Py_RETURN_NONE;
    Py_ssize_t size = PyUnicode_GET_LENGTH(text);
    const char *p = (const char *)PyUnicode_1BYTE_DATA(text);
    const char *end = p + size;
    if (splitlines && (memchr(p, 11, size) || memchr(p, 12, size) ||
                       memchr(p, 28, size) || memchr(p, 29, size) ||
                       memchr(p, 30, size) || memchr(p, 13, size)))
        Py_RETURN_NONE;
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    // At most size bytes can survive whitespace removal. Length-only
    // mode never allocates a sequence buffer or copies sequence bytes.
    char *buf = lengths ? NULL : PyMem_Malloc(size ? size : 1);
    if (!lengths && !buf) {
        Py_DECREF(out);
        return PyErr_NoMemory();
    }
    const char *name = NULL;
    Py_ssize_t n = 0, used = 0;
    while (p < end) {
        const char *lf = memchr(p, 10, end - p);
        const char *stop = lf ? lf : end;
        const char *start = p;
        while (start < stop && space(*start)) ++start;
        while (start < stop && space(stop[-1])) --stop;
        if (start < stop && *start == '>' && (indented || start == p)) {
            if (emit(out, name, n, buf, used) < 0) goto fail;
            name = start + 1;
            n = lengths ? 0 : stop - name;
            used = 0;
        } else if (start < stop) {
            if (buf) memcpy(buf + used, start, stop - start);
            used += stop - start;
        }
        p = lf ? lf + 1 : end;
    }
    if (emit(out, name, n, buf, used) < 0) goto fail;
    PyMem_Free(buf);
    return out;
fail:
    PyMem_Free(buf);
    Py_DECREF(out);
    return NULL;
}

static PyMethodDef methods[] = {
    {"scan", scan, METH_VARARGS, "Scan complete lines in a text block."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_fasta", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__fasta(void) { return PyModule_Create(&module); }
