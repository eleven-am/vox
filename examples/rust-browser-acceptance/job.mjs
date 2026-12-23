const image = process.env.VOX_BROWSER_IMAGE;
const key = process.env.VOX_API_KEY;
const name = process.env.VOX_BROWSER_JOB;
const node = process.env.VOX_BROWSER_NODE;
const reference = process.env.VOX_BROWSER_VOICE_REFERENCE;
if (!/^ghcr\.io\/eleven-am\/speech-cuda-probes@sha256:[a-f0-9]{64}$/.test(image) ||
    !/^[a-f0-9]{64}$/.test(key) ||
    !/^vox-browser-test-[a-z0-9]+$/.test(name) || !/^[a-z0-9][a-z0-9.-]+$/.test(node)) {
    throw new Error("Missing isolated image digest, session key, GPU node, or job identity");
}
if (reference && reference !== `${name}-voice`) {
    throw new Error("Voice reference must belong to this isolated job");
}

console.log(JSON.stringify({
    apiVersion: "batch/v1",
    kind: "Job",
    metadata: { name, namespace: "vox", labels: { "app.kubernetes.io/name": "vox-browser-test" } },
    spec: {
        backoffLimit: 0,
        activeDeadlineSeconds: 3900,
        ttlSecondsAfterFinished: 60,
        template: {
            spec: {
                automountServiceAccountToken: false,
                restartPolicy: "Never",
                runtimeClassName: "nvidia",
                nodeSelector: { "kubernetes.io/hostname": node },
                terminationGracePeriodSeconds: 10,
                ...(reference ? { volumes: [{ name: "voice", secret: { secretName: reference } }] } : {}),
                containers: [{
                    name: "test",
                    image,
                    args: ["serve-bundled", "127.0.0.1:55451"],
                    env: [
                        { name: "VOX_API_KEY", value: key },
                        { name: "VOX_HTTP_LISTEN", value: "127.0.0.1:55435" },
                        { name: "VOX_RTC_TURN_URLS", value: "turn:172.198.1.55:3478?transport=udp" },
                        { name: "VOX_RTC_SERVER_TURN_URLS", value: "turn:172.198.1.55:3478?transport=udp" },
                        { name: "VOX_RTC_TURN_SECRET",
                            valueFrom: { secretKeyRef: { name: "coturn-secret", key: "TURN_SECRET" } } },
                        ...(reference ? [{ name: "VOX_CHATTERBOX_REFERENCE_WAV", value: "/test-voice/reference.wav" }] : []),
                    ],
                    ...(reference ? { volumeMounts: [{
                        name: "voice", mountPath: "/test-voice/reference.wav", subPath: "reference.wav", readOnly: true,
                    }] } : {}),
                    readinessProbe: { exec: { command: ["bash", "-ec", "exec 3<>/dev/tcp/127.0.0.1/55435"] },
                        initialDelaySeconds: 3, periodSeconds: 3 },
                    resources: {
                        requests: { cpu: "250m", memory: "512Mi", "nvidia.com/gpu": 1 },
                        limits: { memory: "6Gi", "nvidia.com/gpu": 1 },
                    },
                    securityContext: {
                        runAsNonRoot: true, runAsUser: 65532, seccompProfile: { type: "RuntimeDefault" },
                        allowPrivilegeEscalation: false, capabilities: { drop: ["ALL"] },
                    },
                }],
            },
        },
    },
}));
