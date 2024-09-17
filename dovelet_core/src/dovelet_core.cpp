#include <nanobind/nanobind.h>

NB_MODULE(_dovelet_core, m) {
    m.def("hello", []() { return "Hello world!"; });
}