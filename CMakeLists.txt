cmake_minimum_required(VERSION 3.18)
project(FastRSPolar LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- Python: ONE interpreter for headers, module suffix and pybind11 ----------
# Priority: -DPython_EXECUTABLE=...  >  active conda env / venv  >  first python3 on PATH.
if(NOT Python_EXECUTABLE)
  foreach(_env CONDA_PREFIX VIRTUAL_ENV)
    if(DEFINED ENV{${_env}})
      foreach(_exe "$ENV{${_env}}/bin/python" "$ENV{${_env}}/python.exe")
        if(NOT Python_EXECUTABLE AND EXISTS "${_exe}")
          set(Python_EXECUTABLE "${_exe}" CACHE FILEPATH "Python interpreter to build for")
        endif()
      endforeach()
    endif()
  endforeach()
endif()
# Switching interpreters in an existing build dir: drop FindPython's cached results
# (include dir, library, ...) from the old one, or it rejects the new interpreter.
if(DEFINED _PRS_LAST_PYTHON AND NOT "${_PRS_LAST_PYTHON}" STREQUAL "${Python_EXECUTABLE}")
  message(STATUS "FastRSPolar: interpreter changed (${_PRS_LAST_PYTHON} -> ${Python_EXECUTABLE}), clearing cached Python results")
  get_cmake_property(_cached CACHE_VARIABLES)
  foreach(_v IN LISTS _cached)
    if(_v MATCHES "^_?(Python|PYTHON|PythonInterp|PythonLibs)_" AND NOT _v STREQUAL "Python_EXECUTABLE")
      unset(${_v} CACHE)
    endif()
  endforeach()
endif()
set(Python_FIND_VIRTUALENV FIRST)
set(Python_FIND_STRATEGY LOCATION)
find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
set(_PRS_LAST_PYTHON "${Python_EXECUTABLE}" CACHE INTERNAL "")

# Never let pybind11 look for Python itself: its legacy ("classic") mode uses
# FindPythonInterp, which takes the NEWEST python3.X anywhere on PATH (e.g. the
# system 3.14 instead of the conda 3.12) and silently builds for that one.
set(PYBIND11_FINDPYTHON ON)
set(PYTHON_EXECUTABLE "${Python_EXECUTABLE}" CACHE FILEPATH "" FORCE)   # very old pybind11

if(DEFINED ENV{CONDA_PREFIX})
  file(REAL_PATH "$ENV{CONDA_PREFIX}" _conda)
  file(REAL_PATH "${Python_EXECUTABLE}" _pyreal)
  string(FIND "${_pyreal}" "${_conda}" _in_env)
  if(NOT _in_env EQUAL 0)
    message(WARNING "A conda env is active ($ENV{CONDA_PREFIX}) but the build uses "
                    "${Python_EXECUTABLE}. If that is a leftover from an earlier configure, "
                    "delete the build directory and configure again.")
  endif()
endif()

# pybind11: use an installed one (pip/conda install pybind11) or fetch a pinned release.
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
                OUTPUT_VARIABLE _pybind11_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(_pybind11_dir)
  find_package(pybind11 CONFIG REQUIRED HINTS "${_pybind11_dir}")
else()
  include(FetchContent)
  FetchContent_Declare(pybind11 GIT_REPOSITORY https://github.com/pybind/pybind11.git GIT_TAG v2.13.6)
  FetchContent_MakeAvailable(pybind11)
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

# NO_EXTRAS: no LTO / LTCG, so the per-file ISA flags below stay isolated per translation unit
pybind11_add_module(_fastrspolar NO_EXTRAS src/module.cpp src/engine_scalar.cpp)

# x86-64: add AVX2 and AVX-512 engines, each compiled with its own ISA flags.
# The module picks one at run time (cpuid), so the binary runs on any x86-64 CPU.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
  target_sources(_fastrspolar PRIVATE src/engine_avx2.cpp src/engine_avx512.cpp)
  target_compile_definitions(_fastrspolar PRIVATE PRS_HAVE_AVX2 PRS_HAVE_AVX512)
  if(MSVC)
    set_source_files_properties(src/engine_avx2.cpp   PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/engine_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(src/engine_avx2.cpp   PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(src/engine_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx2;-mfma")
  endif()
endif()

if(MSVC)
  # /fp:precise is the default; do NOT use /fp:fast (breaks the stable r - z evaluation).
  target_compile_options(_fastrspolar PRIVATE /O2)
else()
  # no -ffast-math: the cancellation-free formulas and Cody-Waite reduction rely on IEEE semantics
  target_compile_options(_fastrspolar PRIVATE -O3 -fno-math-errno)
endif()
target_link_libraries(_fastrspolar PRIVATE OpenMP::OpenMP_CXX)

# Put the built library next to python/fastrspolar.py so `import fastrspolar` just works.
add_custom_command(TARGET _fastrspolar POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:_fastrspolar> ${CMAKE_CURRENT_SOURCE_DIR}/python/
  COMMENT "Copying $<TARGET_FILE_NAME:_fastrspolar> to python/")
# Fail at configure time if the module would not be importable by that interpreter.
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import importlib.machinery as m; print(m.EXTENSION_SUFFIXES[0])"
                OUTPUT_VARIABLE _py_suffix OUTPUT_STRIP_TRAILING_WHITESPACE)
get_target_property(_mod_suffix _fastrspolar SUFFIX)
if(_mod_suffix AND _py_suffix AND NOT _mod_suffix STREQUAL _py_suffix)
  message(FATAL_ERROR "Module suffix ${_mod_suffix} does not match ${Python_EXECUTABLE} "
                      "(${_py_suffix}). Delete the build directory and configure again.")
endif()
message(STATUS "FastRSPolar: building for Python ${Python_VERSION} (${Python_EXECUTABLE}), module suffix ${_mod_suffix}")

install(TARGETS _fastrspolar LIBRARY DESTINATION . RUNTIME DESTINATION .)
