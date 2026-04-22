#!/usr/bin/env bash

usage () {
  echo "Usage: $0 <mode> [--with-caliper] [--with-umpire] [--with-gpu-aware-mpi]"
  echo "  mode: vanilla | proteus | mneme"
  echo "  --with-caliper: (optional) Build with Caliper profiling support"
  echo "  --with-umpire:  (optional) Build with Umpire memory pooling"
  echo "  --with-gpu-aware-mpi: (optional) Enable GPU-aware MPI in HYPRE"
}

build_mode=""
with_caliper=false
with_umpire=false
with_gpu_aware_mpi=false

while [[ $# -gt 0 ]]; do
  case $1 in
    vanilla|proteus|mneme)
      if [[ -n "$build_mode" ]]; then
        echo "Error: mode already specified as '$build_mode'"
        usage
        exit 1
      fi
      build_mode="$1"
      shift
      ;;
    --with-caliper)
      with_caliper=true
      shift
      ;;
    --with-umpire)
      with_umpire=true
      shift
      ;;
    --with-gpu-aware-mpi)
      with_gpu_aware_mpi=true
      shift
      ;;
    *)
      echo "Error: unknown option '$1'"
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$build_mode" ]]; then
  echo "Error: mode not specified"
  usage
  exit 1
fi

echo "Build mode: $build_mode"
echo "With Caliper: $with_caliper"
echo "With Umpire: $with_umpire"
echo "With GPU-aware MPI: $with_gpu_aware_mpi"

ml load cmake/3.29.2
ml load rocm/6.4.0
ml load rocmcc/6.4.0-cce-19.0.0d-magic

set -e

build_hypre(){
  BASE_DIR=$1
  LOCAL_DIR=$2
  hypre_version=$3
  build_mode=$4  # vanilla, proteus, or mneme
  with_umpire=$5  # true/false for Umpire memory pooling
  with_gpu_aware_mpi=$6  # true/false for GPU-aware MPI support
  if [ ! -d hypre ]; then
    git clone --depth 1 --branch $hypre_version https://github.com/hypre-space/hypre.git
  fi

  pushd hypre
  pushd src
  rocm_path=$(realpath $(dirname $(which hipcc))/../)
  rocm_mpi_path=$(realpath $(dirname $(which mpicc))/../)
  make distclean 2>/dev/null || true

  # Umpire configure flags (shared between build modes)
  UMPIRE_FLAGS=""
  if [[ "$with_umpire" == "true" ]]; then
    UMPIRE_FLAGS="--with-umpire --with-umpire-include=${LOCAL_DIR}/include --with-umpire-lib-dirs=${LOCAL_DIR}/lib --with-umpire-libs=umpire"
  fi

  GPU_AWARE_MPI_FLAG=""
  if [[ "$with_gpu_aware_mpi" == "true" ]]; then
    GPU_AWARE_MPI_FLAG="--enable-gpu-aware-mpi"
  fi

  if [[ "$build_mode" == "mneme" ]]; then
    echo "Building HYPRE with Mneme"
    CUFLAGS="-fpass-plugin=${LOCAL_DIR}/lib64/libregdeviceir.so -O3 -DNDEBUG -ffp-contract=fast -std=c++14 -x hip --offload-arch=$ROCM_ARCH" CC=mpicc CXX=mpicxx CXXFLAGS="-std=c++17 -O3 -DNDEBUG -march=native -fPIC" CFLAGS="-O3 -DNDEBUG -march=native -fPIC" ./configure \
      --prefix=$LOCAL_DIR \
      --with-extra-ldpath="${LOCAL_DIR}/lib64/" \
      --with-MPI-libs="mpi mpich mneme_shallow" \
      --with-MPI-lib-dirs=${rocm_mpi_path}/lib \
      --with-MPI-include=${rocm_mpi_path}/include \
      --enable-fortran \
      --enable-mixedint \
      --with-hip \
      ${GPU_AWARE_MPI_FLAG} \
      ${UMPIRE_FLAGS}
  else
    echo "Building HYPRE ($build_mode)"
    CUFLAGS="-O3 -DNDEBUG -ffp-contract=fast -std=c++14 -x hip --offload-arch=$ROCM_ARCH" CC=mpicc CXX=mpicxx CXXFLAGS="-std=c++17 -O3 -DNDEBUG -march=native -fPIC" CFLAGS="-O3 -DNDEBUG -march=native -fPIC" ./configure \
      --prefix=$LOCAL_DIR \
      --with-MPI-libs="mpi mpich" \
      --with-MPI-lib-dirs=${rocm_mpi_path}/lib \
      --with-MPI-include=${rocm_mpi_path}/include \
      --enable-fortran \
      --enable-mixedint \
      --with-hip \
      ${GPU_AWARE_MPI_FLAG} \
      ${UMPIRE_FLAGS}
  fi

  make -j
  make check || true
  make install
  popd
  popd
}

build_metis(){
  BASE_DIR=$1
  LOCAL_DIR=$2
  currDir=$(pwd)
  if [ ! -d metis ]; then 
    git clone --depth 1 https://github.com/mfem/tpls.git
    tar xzf tpls/metis-4.0.3.tar.gz
    mv metis-4.0.3 metis
    rm -rf tpls
  fi

  pushd metis
  # The Makefile in metis is broken
  sed -i 's/^CC = cc$/CC ?= cc/' Makefile.in
  CC=amdclang CXX=amdclang++ CPP=amdclang++ make -j -C Lib OPTFLAGS="-O3 -DNDEBUG -march=native -Wno-error=implicit-function-declaration"
  mkdir -p $LOCAL_DIR/include
  cp libmetis.a $LOCAL_DIR/lib/
  cp Lib/*.h $LOCAL_DIR/include/
  popd
}

build_parmetis(){
  BASE_DIR=$1
  LOCAL_DIR=$2
  currDir=$(pwd)
  if [ ! -d parmetis ]; then 
    curl -OL https://github.com/mfem/tpls/raw/gh-pages/parmetis-4.0.3.tar.gz
    tar xzf parmetis-4.0.3.tar.gz
    mv parmetis-4.0.3 parmetis
  fi

  pushd parmetis
  root_dir=$(pwd)/
  cmake -B build \
    -DCMAKE_CXX_FLAGS="-fPIC" \
    -DCMAKE_C_FLAGS="-fPIC" \
    -DGKLIB_PATH=$root_dir/metis/GKlib \
    -DMETIS_PATH=$root_dir/metis/
    -DCMAKE_INSTALL_PREFIX=$LOCAL_DIR \
    -DSHARED=1 \
    -DCMAKE_C_COMPILER=mpicc \
    -DCMAKE_CXX_COMPILER=mpicxx 
  cmake --build build -j && cmake --install build
}

build_mfem(){
  BASE_DIR=$1
  LOCAL_DIR=$2
  mfem_version=$3  # used for mneme mode
  build_mode=$4  # vanilla, proteus, or mneme
  with_caliper=$5  # true/false for Caliper support
  with_umpire=$6  # true/false for Umpire memory pooling

  # Clone from ZwFink fork for vanilla and proteus modes
  if [[ "$build_mode" == "vanilla" || "$build_mode" == "proteus" ]]; then
    if [ ! -d mfem ]; then
      git clone --branch with-proteus --depth 1 https://github.com/ZwFink/mfem.git
    fi
    pushd mfem

    if [[ "$build_mode" == "proteus" ]]; then
      BUILD_DIR="build-with-proteus"
    else
      BUILD_DIR="build-vanilla"
    fi

    # Add Caliper suffix to build dir if enabled
    if [[ "$with_caliper" == "true" ]]; then
      BUILD_DIR="${BUILD_DIR}-caliper"
    fi

    # Prepare CMake arguments (common to both vanilla and proteus)
    CMAKE_ARGS=(
      -S .
      -B ${BUILD_DIR}
      -DCMAKE_CXX_COMPILER=amdclang++
      -DCMAKE_INSTALL_PREFIX=${LOCAL_DIR}
      -DMFEM_USE_MPI=on
      -DMFEM_USE_HIP=on
      -DMFEM_USE_MINIAPPS=on
      -DHIP_ARCH=${ROCM_ARCH}
      -DHYPRE_DIR=${LOCAL_DIR}
      -DMETIS_DIR=${LOCAL_DIR}
      -DCMAKE_CXX_FLAGS="-munsafe-fp-atomics -ffp-contract=fast"
    )

    # Add Proteus/JIT options for proteus mode, explicitly disable for vanilla
    if [[ "$build_mode" == "proteus" ]]; then
      CMAKE_ARGS+=(
        -DENABLE_JIT=on
        -DPROTEUS_INSTALL_DIR=${LOCAL_DIR}
      )
    else
      # Explicitly disable JIT for vanilla (ZwFink fork defaults it to ON)
      CMAKE_ARGS+=(
        -DENABLE_JIT=off
      )
    fi

    # Add Caliper options if enabled
    if [[ "$with_caliper" == "true" ]]; then
      CMAKE_ARGS+=(
        -DMFEM_USE_CALIPER=ON
        -DCALIPER_DIR=${LOCAL_DIR}
      )
    fi

    # Add Umpire options if enabled
    if [[ "$with_umpire" == "true" ]]; then
      CMAKE_ARGS+=(
        -DMFEM_USE_UMPIRE=ON
        -DUMPIRE_DIR=${LOCAL_DIR}
      )
    fi

    rm -rf ${BUILD_DIR}
    cmake "${CMAKE_ARGS[@]}"
    cmake --build ${BUILD_DIR} -j
    cmake --install ${BUILD_DIR}
    popd
  else
    # mneme mode - use original make-based build with upstream mfem
    if [ ! -d mfem ]; then
      git clone --branch ${mfem_version} --depth 1 https://github.com/mfem/mfem.git
    fi
    pushd mfem
    make distclean

    # Build MFEM with Mneme plugin
    MAKE_ARGS="CXX=mpicxx HIP_ARCH=$ROCM_ARCH HIP_FLAGS=\"-fpass-plugin=${LOCAL_DIR}/lib64/libregdeviceir.so -munsafe-fp-atomics -ffp-contract=fast\" METIS_DIR=$LOCAL_DIR/lib MPICXX=mpicxx HYPRE_OPT=-I${LOCAL_DIR}/include HYPRE_LIB=-L${LOCAL_DIR}/lib"

    # Add Caliper support if enabled
    if [[ "$with_caliper" == "true" ]]; then
      MAKE_ARGS="${MAKE_ARGS} MFEM_USE_CALIPER=YES CALIPER_DIR=${LOCAL_DIR}"
    fi

    # Add Umpire support if enabled
    if [[ "$with_umpire" == "true" ]]; then
      MAKE_ARGS="${MAKE_ARGS} MFEM_USE_UMPIRE=YES UMPIRE_DIR=${LOCAL_DIR}"
    fi

    eval make phip ${MAKE_ARGS} -j
    make -j
    make install
    popd
  fi
  popd
}

build_proteus(){
  BASE_DIR=$1
  LOCAL_DIR=$2
  proteus_version=$3  # e.g., "main"

  # Skip if already installed
  if [ -f "${LOCAL_DIR}/lib64/cmake/proteus/proteusConfig.cmake" ]; then
    echo "Proteus already installed, skipping..."
    return
  fi

  if [ ! -d proteus ]; then
    git clone --depth 1 --branch $proteus_version https://github.com/Olympus-HPC/proteus.git
  fi

  pushd proteus
  BUILD_DIR="build-rocm"
  rm -rf ${BUILD_DIR}  # Clean build directory to avoid cache issues
  mkdir -p ${BUILD_DIR}
  pushd ${BUILD_DIR}

  cmake .. \
    -DLLVM_INSTALL_DIR=${ROCM_PATH}/llvm \
    -DCMAKE_C_COMPILER=amdclang \
    -DCMAKE_CXX_COMPILER=amdclang++ \
    -DPROTEUS_ENABLE_HIP=on \
    -DPROTEUS_ENABLE_MPI=on \
    -DENABLE_TESTS=off \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=${LOCAL_DIR}

  make -j
  make install
  popd
  popd
}

build_caliper(){
  BASE_DIR=$1
  LOCAL_DIR=$2

  if [ -f "${LOCAL_DIR}/lib64/libcaliper.so" ]; then
    echo "Caliper already installed, skipping..."
    return
  fi

  if [ ! -d caliper ]; then
    git clone --depth 1 --branch v2.11.0 https://github.com/LLNL/Caliper.git caliper
  fi

  pushd caliper
  BUILD_DIR="build-rocm"
  rm -rf ${BUILD_DIR}
  mkdir -p ${BUILD_DIR}
  pushd ${BUILD_DIR}

  cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=amdclang \
    -DCMAKE_CXX_COMPILER=amdclang++ \
    -DCMAKE_INSTALL_PREFIX=${LOCAL_DIR} \
    -DWITH_ROCM=ON \
    -DWITH_ROCTRACER=ON \
    -DWITH_LIBUNWIND=ON \
    -DWITH_PTHREAD=ON \
    -DWITH_MPI=OFF \
    -DBUILD_SHARED_LIBS=ON \
    -DROCM_PATH=${ROCM_PATH}

  make -j
  make install
  popd
  popd
}


build_umpire(){
  BASE_DIR=$1
  LOCAL_DIR=$2

  if [ -f "${LOCAL_DIR}/lib/libumpire.a" ]; then
    echo "Umpire already installed, skipping..."
    return
  fi

  if [ ! -d umpire ]; then
    git clone --depth 1 --recurse-submodules --branch v2025.09.0 https://github.com/LLNL/Umpire.git umpire
  fi

  pushd umpire
  BUILD_DIR="build-rocm"
  rm -rf ${BUILD_DIR}
  mkdir -p ${BUILD_DIR}
  pushd ${BUILD_DIR}

  cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=amdclang \
    -DCMAKE_CXX_COMPILER=amdclang++ \
    -DCMAKE_INSTALL_PREFIX=${LOCAL_DIR} \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DENABLE_HIP=ON \
    -DCMAKE_HIP_ARCHITECTURES=${ROCM_ARCH} \
    -DENABLE_FORTRAN=ON \
    -DENABLE_TESTS=OFF \
    -DENABLE_BENCHMARKS=OFF \
    -DENABLE_EXAMPLES=OFF \
    -DENABLE_DOCS=OFF

  make -j
  make install

  # BLT installs libs and cmake configs to build dir; copy to install prefix
  cp lib/libumpire*.a ${LOCAL_DIR}/lib/
  cp -r lib/cmake/* ${LOCAL_DIR}/lib/cmake/
  # Fix library path from build dir to install prefix
  sed -i "s|$(pwd)/lib/|${LOCAL_DIR}/lib/|g" ${LOCAL_DIR}/lib/cmake/umpire/umpire-targets-release.cmake
  # Fix bare 'dl' library reference (MFEM exports it without -l prefix)
  sed -i 's/;dl;/;-ldl;/g' ${LOCAL_DIR}/lib/cmake/umpire/umpire-targets.cmake
  popd
  popd
}

mkdir -p deps/
pushd deps/
BASE_DIR=$(pwd)
LOCAL_DIR=$(pwd)/usr/${SYS_TYPE}/
mkdir -p ${LOCAL_DIR}
mneme_config=$(realpath user.mk)
# build_mode is already set at the top of the script
proteus_version="mpi-timetrace"
mneme_version="develop"


if [ -z "${ROCM_PATH}" ]; then
  echo "ROCM_PATH is not set or is empty"
  echo "... cannot build proteus without ROCM_PATH"
  exit
else
  echo "ROCM_PATH is '$ROCM_PATH'"
fi
 
# export LLVM_INSTALL_DIR=${ROCM_PATH}/llvm
export LLVM_INSTALL_DIR=${ROCM_PATH} # if using pip
echo "LLVM_INSTALL_DIR = ${ROCM_PATH}"

export ROCM_ARCH=$(rocm_agent_enumerator | sed -n 1p)

if [ -z "${ROCM_ARCH}" ]; then
  echo "ROCM_ARCH is not set or is empty"
  exit
else
  echo "ROCM_ARCH = ${ROCM_ARCH}"
fi

# Mode-specific setup
if [[ "$build_mode" == "mneme" ]]; then
  if [[ ! -d "mneme-env" || ! -f "./mneme-env/bin/activate" ]]; then
    python3 -m venv mneme-env
    echo "Created virtual env $(pwd)/mneme-env"
  fi
  source ./mneme-env/bin/activate
  echo "activated virtual env $(pwd)/mneme-env"

  if [[ ! -d "Mneme" ]]; then
    git clone --depth 1 --branch $mneme_version https://github.com/Olympus-HPC/Mneme.git
  fi

  pip install --upgrade pip
  pip install ./Mneme
  pip install flux-python # Useful to run Mneme with Flux
  mkdir -p ${LOCAL_DIR}/lib64

  echo "Copying Mneme libs to ${LOCAL_DIR}/lib64"
  cp -r Mneme/build/lib/lib64/*.so ${LOCAL_DIR}/lib64
  cp Mneme/build/src/python/libmneme.so Mneme/python/mneme/
fi

if [[ "$build_mode" == "proteus" ]]; then
  echo "Building Proteus"
  build_proteus ${BASE_DIR} ${LOCAL_DIR} $proteus_version
fi

# Build Caliper if requested
if [[ "$with_caliper" == "true" ]]; then
  echo "Building Caliper"
  build_caliper ${BASE_DIR} ${LOCAL_DIR}
fi

# Build Umpire if requested (must be before HYPRE and MFEM)
if [[ "$with_umpire" == "true" ]]; then
  echo "Building Umpire"
  build_umpire ${BASE_DIR} ${LOCAL_DIR}
fi

echo "Building HYPRE"
build_hypre ${BASE_DIR} ${LOCAL_DIR} v2.32.0 $build_mode $with_umpire $with_gpu_aware_mpi
echo "Building METIS"
build_metis ${BASE_DIR} ${LOCAL_DIR}
echo "Building MFEM"
build_mfem ${BASE_DIR} ${LOCAL_DIR} v4.7 $build_mode $with_caliper $with_umpire

# Set MFEM_DIR based on build mode and caliper flag
if [[ "$build_mode" == "proteus" ]]; then
  if [[ "$with_caliper" == "true" ]]; then
    sed -i 's|^MFEM_DIR ?= \.\./mfem$|MFEM_DIR ?= deps/mfem/build-with-proteus-caliper/|' makefile
  else
    sed -i 's|^MFEM_DIR ?= \.\./mfem$|MFEM_DIR ?= deps/mfem/build-with-proteus/|' makefile
  fi
elif [[ "$build_mode" == "vanilla" ]]; then
  if [[ "$with_caliper" == "true" ]]; then
    sed -i 's|^MFEM_DIR ?= \.\./mfem$|MFEM_DIR ?= deps/mfem/build-vanilla-caliper/|' makefile
  else
    sed -i 's|^MFEM_DIR ?= \.\./mfem$|MFEM_DIR ?= deps/mfem/build-vanilla/|' makefile
  fi
else
  # mneme mode uses the original make-based build (no build dir suffix)
  sed -i 's|^MFEM_DIR ?= \.\./mfem$|MFEM_DIR ?= deps/mfem/|' makefile
fi

sed -i 's/^LAGHOS_LIBS = \$(MFEM_LIBS) \$(MFEM_EXT_LIBS)$/LAGHOS_LIBS = \$(MFEM_LIBS) \$(MFEM_EXT_LIBS) -lHYPRE -lrocsparse -lrocrand/' makefile
sed -i 's/cd \$(<D); \$(CCC) -c \$(<F)/cd \$(<D); \$(CCC) -fgpu-rdc -c \$(<F)/' makefile
sed -i 's/\$(MFEM_CXX) \$(MFEM_LINK_FLAGS) -o laghos/\$(MFEM_CXX) \$(MFEM_LINK_FLAGS) -fgpu-rdc --hip-link -o laghos/' makefile

if [[ "$build_mode" == "mneme" ]]; then
  echo "Building Laghos with Mneme"
  LDFLAGS=${LOCAL_DIR}/lib64/libmneme_shallow.so make -j
else
  echo "Building Laghos ($build_mode)"
  make -j
fi
