ARG distrib_img
# create intermediate image to hide credentials
ARG repository=public.ecr.aws/docker/library/alpine
ARG tag=3.23.8
ARG digest=sha256:469c9ea410b9215eaee7976ba6c0639039b444be8e5d638f7abbada189971eb2
FROM ${repository}:${tag}@${digest}

# install git
RUN apk add git

# add credentials on build
# final:  git checkout hash
ARG GIT_OAUTH_TOKEN
RUN cd /opt \
 && git clone https://$GIT_OAUTH_TOKEN@github-fn.jpl.nasa.gov/NISAR-ADT/SoilMoisture \
 && git clone https://github.com/isce-framework/nisarqa.git \
 && cd /opt/nisarqa && git checkout v17.2.0 && rm -rf .git \
 && cd /opt/SoilMoisture && git checkout v0.4.7 && rm -rf .git

FROM $distrib_img

# Soil Moisture
COPY soilmoisture-spec-file.txt /tmp/spec-file.txt
RUN conda create -n SoilMoisture --file /tmp/spec-file.txt && conda clean -ay

# copy the repo from the intermediate image
COPY --from=0 /opt/nisarqa /opt/nisarqa
COPY --from=0 /opt/SoilMoisture /opt/SoilMoisture

# install
RUN cd /opt/nisarqa && pip install --no-deps .
RUN cd /opt/SoilMoisture/src && conda run -n SoilMoisture make install

# Add image labels following Open Containers Initiative specifications
# (https://github.com/opencontainers/image-spec/blob/main/annotations.md)
ARG CREATION_DATETIME
ARG ISCE3_VERSION
ARG GIT_COMMIT
LABEL "org.opencontainers.image.created"="${CREATION_DATETIME}"
LABEL "org.opencontainers.image.version"="${ISCE3_VERSION}"
LABEL "org.opencontainers.image.revision"="${GIT_COMMIT}"
LABEL "org.opencontainers.image.url"="https://github.com/isce-framework/isce3"
LABEL "org.opencontainers.image.licenses"="Apache-2.0"
