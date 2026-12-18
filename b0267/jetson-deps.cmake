# Native dependencies for JetPack 6 (Ubuntu 22.04, ARM64).
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    message(FATAL_ERROR "The automatic B0267 build requires an ARM64 Linux Jetson.")
endif()

set(deps "${CMAKE_CURRENT_BINARY_DIR}/deps")
function(download_checked name url digest)
    message("Preparing ${name} in ${deps}")
    file(DOWNLOAD "${url}" "${deps}/${name}"
         EXPECTED_HASH "SHA256=${digest}" TLS_VERIFY ON TIMEOUT 120)
endfunction()

# The public wheel includes the C++ SDK. Extract only the native package.
list(APPEND CMAKE_PREFIX_PATH "${deps}/bcamsync")
find_package(BCamSync CONFIG QUIET)
if(NOT BCamSync_FOUND)
    download_checked(bcamsync.whl
        "https://github.com/Brown-LEMS/B-CamSync/releases/download/rolling/bcamsync-0.1.0-cp311-cp311-linux_aarch64.whl"
        "42e2678d9e3ff589c3173ee0b61f7ef57770bad822b4c5a97ebc0306914ef7ee")
    file(ARCHIVE_EXTRACT INPUT "${deps}/bcamsync.whl" DESTINATION "${deps}/bcamsync"
         PATTERNS "include/*" "lib/*")
endif()

# Keep headers and the shared library from the same Ubuntu package build.
if(NOT X264_INCLUDE_DIR OR NOT X264_LIBRARY)
    function(unpack_x264 package digest)
        set(archive "${package}_0.163.3060+git5db6aa6-2build1_arm64.deb")
        download_checked("${archive}" "https://ports.ubuntu.com/ubuntu-ports/pool/universe/x/x264/${archive}" "${digest}")
        execute_process(COMMAND dpkg-deb -x "${deps}/${archive}" "${deps}/x264" RESULT_VARIABLE result)
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "Could not extract ${archive}")
        endif()
    endfunction()
    unpack_x264(libx264-163 "f483cad45a9fe69edd9936a981d5e4fd1aa633f85a5be00bdd62e45152b30a4e")
    unpack_x264(libx264-dev "85d62af2e72458710f38524eb5e2a4c128c4f7f2e6587ea8128e5bfafbea926d")
    set(X264_INCLUDE_DIR "${deps}/x264/usr/include" CACHE PATH "x264 headers" FORCE)
    set(X264_LIBRARY "${deps}/x264/usr/lib/aarch64-linux-gnu/libx264.so" CACHE FILEPATH "x264 library" FORCE)
endif()
