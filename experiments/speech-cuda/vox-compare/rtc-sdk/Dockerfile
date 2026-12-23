ARG VOX_BUNDLE
ARG VOX_BINARY
FROM ${VOX_BINARY} AS candidate

FROM rust:1.99-bookworm AS sdk-build
WORKDIR /work
COPY experiments/speech-cuda/vox-compare/rtc-sdk/Cargo.toml ./
COPY experiments/speech-cuda/vox-compare/rtc-sdk/src ./src
RUN cargo build --release --jobs 2

FROM node:24-bookworm-slim AS browser-build
WORKDIR /probe
RUN npm install --omit=dev --save-exact @eleven-am/vox-rtc-client@0.2.5 @eleven-am/vox-rtc-server@0.2.8 playwright@1.66.0
COPY experiments/speech-cuda/vox-compare/rtc-sdk/browser.mjs experiments/speech-cuda/vox-compare/rtc-sdk/voiced.mjs experiments/speech-cuda/vox-compare/rtc-sdk/voiced.test.mjs ./
RUN node --test voiced.test.mjs

FROM ${VOX_BUNDLE}
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/playwright
COPY --from=candidate /usr/local/bin/vox /usr/local/bin/vox
COPY --from=browser-build /usr/local/bin/node /usr/local/bin/node
COPY --from=browser-build /probe/ /opt/vox-rtc-sdk-check/
COPY --from=sdk-build /work/target/release/vox-rtc-sdk-check /usr/local/bin/
COPY --chmod=755 experiments/speech-cuda/vox-compare/rtc-sdk/run.sh /usr/local/bin/vox-rtc-check
WORKDIR /opt/vox-rtc-sdk-check
RUN /usr/local/bin/node node_modules/playwright/cli.js install --with-deps chromium && rm -rf /var/lib/apt/lists/*
