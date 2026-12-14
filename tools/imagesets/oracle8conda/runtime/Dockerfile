# Use pinned oraclelinux:8 image
ARG repository=cae-artifactory.jpl.nasa.gov:16003/gov/nasa/jpl/iems/sds/infrastructure/base/jplsds-oraclelinux
ARG tag=8.10.261203
ARG digest=sha256:d489a65aaa447ff6df934ee0ed7e5007657d2a685c7fc5cb174eb87a56f8751c
FROM ${repository}:${tag}@${digest}

# install latest miniforge
ARG conda_prefix
RUN curl -sSL https://github.com/conda-forge/miniforge/releases/download/25.11.0-1/Miniforge3-Linux-x86_64.sh \
        -o Miniforge3.sh \
 && bash Miniforge3.sh -b -p $conda_prefix \
 && rm Miniforge3.sh
ENV PATH="$conda_prefix/bin:$PATH"
ENV LD_LIBRARY_PATH=$conda_prefix/lib

# use the libmamba solver, which is faster and has better diagnostics
RUN conda config --set solver libmamba

COPY spec-file.txt /tmp/spec-file.txt
RUN conda install --yes --file /tmp/spec-file.txt \
 && conda clean -ay \
 && rm -rf /opt/conda/pkgs \
 && rm /tmp/spec-file.txt

# set up conda environment
RUN echo ". $conda_prefix/etc/profile.d/conda.sh" >> /etc/bashrc \
 && echo "conda activate base"                    >> /etc/bashrc
ENV GDAL_DATA=$conda_prefix/share/gdal
ENV GDAL_DRIVER_PATH=$conda_prefix/lib/gdalplugins
ENV PROJ_LIB=$conda_prefix/share/proj
ENV MPLCONFIGDIR=/tmp

# In GDAL>=3.10, constructing a "MEM" raster from a pointer address is disallowed by
# default for security reasons. See https://gdal.org/en/stable/drivers/raster/mem.html.
ENV GDAL_MEM_ENABLE_OPEN=YES

# https://github.com/NVIDIA/nvidia-container-runtime#environment-variables-oci-spec
ENV NVIDIA_VISIBLE_DEVICES all
ENV NVIDIA_DRIVER_CAPABILITIES compute,utility

# Specify the minimum driver version required on the host. The CUDA runtime libraries
# installed within the container are backwards compatible with older drivers within the
# same major version family. However, a newer driver may still be required if the GPU
# architecture is different from the architectures that we target when compiling ISCE3
# within the container image.
ENV NVIDIA_REQUIRE_CUDA "cuda>=11"
