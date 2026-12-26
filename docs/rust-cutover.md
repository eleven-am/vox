# Kubernetes cutover card for Roy

**Status** ISIS v0.0.30 and the Rust candidate support one-time WebSocket
credentials. Cutover still needs the client upgrades to use the protected
socket and a successful GPU acceptance run. Revalidate the runtime settings
and client steps on the reviewed release commit, then send homelab the tag,
digests, commit, and settings. Schedule GPU acceptance with Roy before
changing the production route.

The December 26 cluster record showed Python v0.2.137 on `vox-deployment`
and an earlier Rust build on `vox-rust` in namespace `vox`. Confirm the
live state before scheduling.

## 1. Stage the candidate and a rollback

During staging, inspect live state read-only. Prepare all routing, ISIS,
deployment and caller changes offline. Homelab activates the isolated
configuration in step 2.4 and the stable configuration in section 3 only
after Roy approves each window.

1. After approval to publish, build the reviewed commit with
   `heavy docker build --platform linux/amd64 --target bundled -f rust/Dockerfile -t "$CANDIDATE_TAG" .`.
   Publish the reviewed image and record its full digest as `CANDIDATE_IMAGE`.
   Stage the same commit's `compatibility-test`, `voice-test` and
   `live-grpc-test` images by digest for acceptance.
2. Run `kubectl -n vox get deployment vox-deployment vox-rust` and
   `kubectl -n vox get svc,httproute`. Record the current image digests, replica
   counts, Rust service name, and the HTTP and gRPC route configuration. Save
   the current route manifests as applyable rollback manifests, dropping
   server-managed metadata and status. Retain the Python deployment,
   image, volume, service, and credential references for rollback.
   For each service and browser backend, record the working client version,
   endpoint, authentication mode, socket setup and secret references. Stage
   its previous configuration or a tested fallback to Python authentication.
   Prepare a separate reversal record for each origin. Inventory HTTP and
   gRPC routes, gateway policies, ISIS registrations, credentials and grants.
   For each resource record its identifier, previous state and restore steps
   or, for a new resource, the exact disable procedure. Keep secret values
   out of the card. Use a dedicated test origin with no existing live routes
   or callers.

   For each HTTPRoute involved, set `ROUTE` from the inspection and save it
   in the private, preselected rollback directory:

   ```sh
   kubectl -n vox get httproute "$ROUTE" -o json |
     jq 'del(.status, .metadata.uid, .metadata.resourceVersion, .metadata.generation,
             .metadata.creationTimestamp, .metadata.managedFields)' \
     > "$ROLLBACK_DIR/$ROUTE.json"
   ```
3. Prepare the acceptance and production manifests for `deployment/vox-rust`
   in namespace `vox`. Render the manifests without applying them during staging.
   Both manifests must use the same full `CANDIDATE_IMAGE` reference pinned
   by digest, one replica and the Recreate rollout strategy. Verify the
   rendered image reference before each apply and the deployed pod image
   after each rollout. A different digest requires a new acceptance run.
   Set `VOX_ISIS_AUDIENCE` to the corresponding test or stable service origin
   and `VOX_ISIS_TRUSTED_PROXIES` to the verified Envoy Gateway peer CIDR.
   The previously identified pod CIDR was `10.244.0.0/24`. Set
   `VOX_ISIS_ISSUER` if the resource uses a different issuer from
   `https://isis.maix.ovh`. Clear `VOX_API_KEY` and the retired
   `VOX_RTC_TURN_USERNAME`, `VOX_RTC_TURN_CREDENTIAL`, and
   `VOX_RTC_TURN_CREDENTIAL_TTL_SECONDS` settings. Use the actual browser
   origins for CORS and preserve TURN via secret references.
   Prepare separate test and stable gateway and ISIS configurations.
   Each configuration defines one resource at the Vox origin root with `vox:transcribe`,
   `vox:speak`, `vox:converse`, and `vox:admin`. Forward the public method
   and path for both HTTP and gRPC without rewriting them. Run one Rust
   replica while replay tracking is process-local. Keep the `GET /v1/socket`
   WebSocket upgrade behind ext_authz. Forward the upgrade headers to ISIS,
   apply its protocol-header replacement and removals, redact the protocol
   offer from logs, and disable retries of the check and upgrade.
   Route `/health`, `/healthz`, `/v1/health`, and `/readyz` without ISIS
   authorization. Prepare service OAuth credential references and grants for
   Readable, Ferret, and any other calling services. Browser backends
   exchange those credentials for fresh `vox:converse` socket tokens. Service
   clients send the Bearer credential in the upgrade headers.
4. Stage a separate persistent Rust voice store. If an import is needed,
   point `vox import-python-voices` at a private read-only snapshot and
   the Rust destination. Verify the expected voice IDs. Keep the Python
   volume apart from the Rust writer.

### Reverse an origin change

Use the selected origin's record from step 1.2, including partially applied
changes. Stop candidate forwarding on every new or modified HTTP and
gRPC route and verify traffic has stopped. Leave all new routes disabled.
Disable each new gateway policy, grant, credential and ISIS registration.
Restore pre-existing registrations, credentials, grants and gateway policies
to their recorded state. Then restore every modified pre-existing route
to its original configuration and activation state, including routes that
were inactive before the window. Skip unchanged resources. Verify the
resulting configuration against the record. Keep traffic drained and escalate to homelab if a
change cannot be reversed.

## 2. Run GPU acceptance before switching the route

1. Use a Roy-approved window on the 5060 Ti. Before draining traffic,
   rehearse client rollback against the working Python route. For each
   caller, start an isolated copy with its proposed ISIS configuration,
   restore the recorded Python version and settings, then restart it.
   Verify each supported flow with a test identity, including transcription,
   speech and a fresh RTC call through the restored browser backend.
   Record the results. Stop before changing deployments if any flow fails.
2. Drain client traffic. Preserve the replica counts recorded in step 1.2.
   Scale down the previous Rust deployment. On a shared GPU, stop both with
   `kubectl -n vox scale deployment/vox-deployment deployment/vox-rust --replicas=0`.
   If Python stays up, use
   `kubectl -n vox scale deployment/vox-rust --replicas=0` and pin all
   acceptance Jobs and the candidate to a verified separate GPU.
   Wait for scaled-down pods to exit and confirm available memory before
   starting each test. A previous concurrent run exhausted GPU memory.
3. Run the three acceptance images as one-shot jobs, one at a time, requesting
   one NVIDIA GPU with the cluster's confirmed NVIDIA runtime class.
   Use a disposable store and retain logs. Record each Job name in namespace
   `vox` for this window. Confirm that each Job completes and its pods stop
   using the GPU before starting the next Job or the candidate.

   | Image target | Job arguments and fixtures |
   | --- | --- |
   | `compatibility-test` | Use its default entrypoint and arguments. The image carries the bundled model paths and the HTTP and gRPC test binary. |
   | `voice-test` | Use its default command. Mount two test voice references read-only and set `VOX_VOICE_TEST_REFERENCE_A` and `VOX_VOICE_TEST_REFERENCE_B` to those paths. |
   | `live-grpc-test` | Stage an isolated writable `/assets` volume with the image's `stage` argument. Then run the same digest with `args: ["run"]` and the staged volume mounted at `/assets`. |

4. Activate only the isolated test ISIS registration and grants. Apply the
   test gateway policy and routes for that origin. Verify they cannot
   receive stable traffic and leave stable credentials unchanged. Run
   `kubectl -n vox apply -f "$RUST_TEST_DEPLOYMENT_MANIFEST"` with one replica,
   then `kubectl -n vox rollout status deployment/vox-rust --timeout=10m` and verify
   `/readyz`. Through ISIS, run the
   [comparison probe](../experiments/speech-cuda/vox-compare/README.md#wire-contract-probe)
   with the same public recording and reference as the pinned Python
   baseline. Check model and voice discovery, transcription formats,
   and synthesis with both Kokoro and Chatterbox.
5. Run isolated copies of every proposed caller and browser backend,
   including Readable and Ferret, against the protected candidate route.
   Use the exact client and SDK builds proposed for production with their
   intended ISIS grants and browser origins. Record each version and its
   results for every supported flow, including recognition, language changes,
   voice selection and speech playback. Require a real call and rescue for
   each RTC client. After setup hands control to the data channel, interrupt
   the media path long enough to trigger rescue. Restore connectivity within
   the 15-second grace period. Verify that the backend issues a fresh
   single-use socket credential for the same caller and session, the socket
   rejoins through ISIS, and the ICE restart restores decoded audio and
   data-channel control. Confirm the rescue socket closes and a hang-up
   ends the call. A new session or an unprotected socket fails this check.
   Verify saved voices by playback, exercise interruptions and
   mixed load, and record latency and peak GPU memory.
6. Present the results and any parity exceptions to Roy. An incomplete
   GPU run, broken user flow, or unaccepted behavior difference holds cutover.
   If acceptance fails or the window closes without approval, follow the
   [full rollback procedure](#4-roll-back), including client restoration,
   before reopening traffic.

## 3. Switch and verify

Keep traffic drained until all checks pass. On any failure or timeout in
this section, including deployment, route and client changes, stop the
switch and follow the [full rollback procedure](#4-roll-back).

1. Stop both deployments even if acceptance used a separate GPU. Run
   `kubectl -n vox scale deployment/vox-deployment deployment/vox-rust --replicas=0`.
   Wait for all Python and acceptance pods to exit. Confirm zero replicas
   and available production GPU capacity. Check the production
   image against the accepted digest as required in step 1.3.
   [Reverse the test origin changes](#reverse-an-origin-change) and confirm
   the test endpoint cannot reach the Rust service before reusing it. Activate
   the stable ISIS registration and caller grants from step 1.3. Apply the
   reviewed production manifest with the stable ISIS audience using
   `kubectl -n vox apply -f "$RUST_DEPLOYMENT_MANIFEST"`. Run
   `kubectl -n vox rollout status deployment/vox-rust --timeout=10m`
   and check `/health` and `/readyz`.
2. Activate the reviewed gateway policy and route manifests for the stable Vox
   hostname, pointing the HTTP and gRPC backend references to the Rust
   service, with `kubectl -n vox apply -f "$RUST_ROUTE_MANIFESTS"`.
   Check the route conditions for `Accepted` and `ResolvedRefs`.
   Keep the Python deployment at zero replicas during the GPU cutover.
3. Activate the exact client and backend versions recorded in step 2.5
   with the stable endpoint, ISIS credential references and socket-token
   exchange. Restart callers that read credentials at startup.
4. Repeat the authenticated upload, speech, model and voice list, and RTC
   call from the approved applications on the stable hostname. Reopen traffic
   only after these checks pass. Monitor response errors, readiness,
   model worker restarts, and CUDA OOM during the agreed watch window.

## 4. Roll back

1. Drain traffic and stop scheduling tests. For each unfinished acceptance
   Job recorded for this window, set `JOB` to its name and suspend it with
   `kubectl -n vox patch job "$JOB" --type=merge -p '{"spec":{"suspend":true}}'`.
   Check `kubectl -n vox get pods -l "job-name=$JOB"` until no pod is
   pending, running or terminating. Leave suspended Jobs paused.
   Scale Rust down with
   `kubectl -n vox scale deployment/vox-rust --replicas=0`. Wait for its
   GPU pod to exit. Verify the GPU has capacity before restoring Python.
2. Restore `vox-deployment` to its recorded replica count with
   `kubectl -n vox scale deployment/vox-deployment --replicas="$PYTHON_REPLICAS"`.
   Wait with `kubectl -n vox rollout status deployment/vox-deployment --timeout=10m`.
3. [Reverse the origin changes](#reverse-an-origin-change) for both test
   and stable origins. For the stable route restoration step, apply only
   the saved original HTTP and gRPC manifests using
   `kubectl -n vox apply -f "$ROLLBACK_DIR"`. Verify that no candidate
   route remains active and the original Python traffic reaches Python.
4. Restore the recorded client and browser backend versions, endpoints,
   Python credential references and socket configuration. Restart callers
   that read credentials at startup. Verify transcription, synthesis and a
   fresh RTC call from the restored applications before reopening traffic.
   Retain the Rust store and test logs for diagnosis.
