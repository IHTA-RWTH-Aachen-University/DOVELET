# Set the minimum CMake version and policies for highest tested version
cmake_minimum_required (VERSION 3.20)

# Set up the project and ensure there is a working C++ compiler
project (dovelet_core LANGUAGES CXX)

# Warn if the user invokes CMake directly
if (NOT SKBUILD)
	message (
		WARNING
			"\
  This CMake file is meant to be executed using 'scikit-build-core'.
  Running it directly will almost certainly not produce the desired
  result. If you are a user trying to install this package, use the
  command below, which will install all necessary build dependencies,
  compile the package in an isolated environment, and then install it.
  =====================================================================
   $ pip install .
  =====================================================================
  If you are a software developer, and this is your own package, then
  it is usually much more efficient to install the build dependencies
  in your environment once and use the following command that avoids
  a costly creation of a new virtual environment at every compilation:
  =====================================================================
   $ pip install nanobind scikit-build-core[pyproject]
   $ pip install --no-build-isolation -ve .
  =====================================================================
  You may optionally add -Ceditable.rebuild=true to auto-rebuild when
  the package is imported. Otherwise, you need to rerun the above
  after editing C++ files."
	)
endif ()

set (BUILD_SHARED_LIBS OFF)

add_subdirectory (external_libs/ITACoreLibs EXCLUDE_FROM_ALL)

find_package (
	Python 3.9 REQUIRED
	COMPONENTS Interpreter Development.Module
	OPTIONAL_COMPONENTS Development.SABIModule
)

find_package (nanobind CONFIG REQUIRED)

nanobind_add_module (_${PROJECT_NAME} STABLE_ABI src/dovelet_core.cpp)

target_link_libraries (_${PROJECT_NAME} PRIVATE ITADSP::ITADSP)

nanobind_add_stub (
	${PROJECT_NAME}_stub
	MODULE
	_${PROJECT_NAME}
	DEPENDS
	_${PROJECT_NAME}
	PYTHON_PATH
	$<TARGET_FILE_DIR:_${PROJECT_NAME}>
	OUTPUT
	_${PROJECT_NAME}.pyi
)

install (TARGETS _${PROJECT_NAME} LIBRARY DESTINATION ${PROJECT_NAME})

if (${SKBUILD_STATE} STREQUAL "editable")
	install (
		FILES ${CMAKE_BINARY_DIR}/_${PROJECT_NAME}.pyi
		DESTINATION ${PROJECT_NAME}
		RENAME __init__.pyi
	)
	install (
		FILES ${CMAKE_BINARY_DIR}/_${PROJECT_NAME}.pyi
		DESTINATION ${PROJECT_NAME}/_${PROJECT_NAME}
		RENAME __init__.pyi
	)
	file (MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/generated)
	file (TOUCH ${CMAKE_BINARY_DIR}/generated/__init__.py)
	install (FILES ${CMAKE_BINARY_DIR}/generated/__init__.py DESTINATION ${PROJECT_NAME}/_${PROJECT_NAME})
else ()
	install (FILES ${CMAKE_BINARY_DIR}/_${PROJECT_NAME}.pyi DESTINATION ${PROJECT_NAME})
endif ()
