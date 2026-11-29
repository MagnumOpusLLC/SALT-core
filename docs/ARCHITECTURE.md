# SALT architecture

SALT is a **state-assured latent-transition engine**. This document is the current
public design authority for execution, resources, state, backends, and service
ownership. Historical implementation discussions and experiment results are not
part of SALT-core.

## 1. Design roots

1. stateful inference;
2. bit-identical computation within an authenticated model/quant/package track;
3. portable C99 engine authority;
4. deterministic math and reduction order;
5. bounded resource ownership;
6. canonical disk-mapped weight access;
7. controlled native sampling and randomness.

These roots make inference state reusable without moving arithmetic, token
selection, or commit authority into wrappers or physical backends.

## 2. Authority hierarchy

A lower layer may optimize physical realization but cannot redefine a higher
layer.

| Layer | Authority |
|---|---|
| Portable C engine | Operation order, deterministic math, target verification, sampling/RNG, tentative state, rollback, KV/state transitions, commit, and publication. |
| Model package | Geometry, tensor roles, graph, tokenizer/template, quantization track, state layout, stop data, package authentication, and model/platform recipes. |
| CPU | Reference interpreter and deterministic disjoint-slice execution through startup-owned workers. |
| Metal/CUDA/HIP | Subordinate execution of admitted cells into canonical destinations using engine-owned resources. |
| Python/server | Artifact authentication, request admission, HTTP/SSE presentation, process supervision, session affinity, and explicit export/import transport. |

Python and backends must not become peer samplers, position trackers, KV owners,
route selectors, or commit controllers.

## 3. One semantic program

PREFILL, ordinary decode, and TARGET verification are entry views over one
portable semantic program and one state/resource authority:

```text
PREFILL       prompt rows -> canonical live KV -> parent logits
DECODE        parent logits/proposal sources -> exact transition
TARGET        causal candidate rows -> validity vector -> accepted prefix
COMMIT        publish only target-authorized token/KV/state
```

Known PREFILL rows write directly to live session KV. TARGET uses fixed tentative
seats; rejected rows never become committed state. Commit advances visibility and
position over the winning prefix rather than copying from a peer state arena.

Physical completion order, worker identity, resource-arrival order, or backend
lane cannot select a token or winner. Publication occurs only after required
work, backend status, state checks, and resource releases complete.

## 4. Compute-shape vocabulary

The symbols describe separate boundaries:

| Symbol | Meaning |
|---|---|
| `B` | Row width admitted for a compute stage, such as PREFILL. |
| `N` | NFQ base tile count in each fanout lane. |
| `F` | Isolated tentative fanout lanes. |
| `Q` | Ordered alternatives available during one tile's bounded worker lifetime. |
| `W` | Physical worker/backend-lane capacity. |
| `X` | Causal row ceiling of one X-TARGET verification attempt. |

The configured NFQ candidate surface is `N × F × Q`. Worker admission is based
on the base surface `N × F = n × W` for an integral multiplier `n`. `X` is
independent of N/F/Q and controls causal TARGET rows, not proposal/search width.

One X-TARGET attempt computes its proposed rows causally, forms a validity vector,
and stops at the first mismatch. Only the accepted prefix commits. Token-ID
proposals are tentative and carry no state authority. Full-model rollout used
only to manufacture a proposal is not an admissible proposer.

Canonical definitions and recipe flags are in [`TERMINOLOGY.md`](TERMINOLOGY.md).

## 5. Canonical weights and addresses

Authenticated compressed files are the sole learned-weight payload authority.
Each model package defines its complete file set, layouts, offsets, tokenizer,
quantization identity, and receipts.

CPU-parsed tensor records own:

- logical identity;
- encoding and shape;
- canonical source range;
- canonical destination;
- compatibility identity.

Backend resources are bounded views or staging bindings derived from those
records. Device addressability, mapped extent, READY state, or physical residency
does not create a peer tensor index. Runtime repacks, copied expert pools,
backend-private weight packages, and secondary address maps are forbidden.

## 6. Resource lifecycle

Capacity is established before operation:

1. **Process-lifetime capacity** — arenas, descriptors, slots, worker pools,
   queues, backend contexts, and source identities are initialized once.
2. **Demand readiness** — canonical views and admitted cache/expert seats may
   become READY, resident, retained, or evicted within fixed bounds.
3. **Operation leases** — an active seat/view remains protected through its last
   CPU consumer or backend completion fence and releases on every exit path.

Runtime may populate existing seats but cannot grow capacity, add a second
payload arena, create replacement resource authorities, or silently change a
requested backend mode.

On Metal, selected-expert resources remain cache-owned expert views. A qualified
recipe may attach those existing views to one initialization-owned
`MTLResidencySet`; bind/unbind updates set membership, while the set replaces
repeated command-level resource declarations. The set owns no payload bytes,
cache policy, seat assignment, mapping, lease, arithmetic, or state.

## 7. Deterministic computation

Bit identity is an engine property, not a wrapper comparison. Within one accepted
track:

- operation order and arithmetic helpers are fixed;
- FMA contraction, approximations, and reductions are explicit;
- parallel workers write disjoint preassigned destinations;
- completion order cannot affect accumulation, routing, selection, or commit;
- physical backend changes must preserve output tokens, complete KV, and
  committed state bytes.

A faster realization that changes state is defective and is not promoted as a
new baseline.

## 8. Live state, KV, and export

Each engine seat owns one mutable live session and one canonical KV/state
sequence. Seats are isolated; a service may move only an idle committed session
through explicit authenticated export, reset, and import.

A model may expose distinct state classes without merging their boundaries:

- immutable/shared prefix;
- replaceable factual rows rooted in the exact shared parent;
- private session continuation;
- unpublished tentative TARGET state.

Import validates model, quantization, package, geometry, position, state class,
and required parent identity before mutation. Export is an explicit portable-C
materialization transaction, not a per-operation side effect. Cross-track loading
fails closed.

Persistent state is sensitive computation and never confers action authority.
See [`COGNITIVE-STATE-RISK.md`](COGNITIVE-STATE-RISK.md).

## 9. DPR boundary

Dynamic Performance Reference (DPR) is a portable-C exact-reuse and proposal
mechanism over the ordinary model session. It is not prompt content, a Python
controller, or a second mutable KV arena.

- Parent-exact reuse may supply an authenticated computed transition.
- ND may propose token trajectories.
- NM may propose where canonical compute/resources matter.
- The live target remains the only arithmetic, acceptance, KV, and commit
  authority.

ND and NM are independently admissible. Misses return to the ordinary engine
candidate/decode handoff; DPR cannot authorize a target-model rollout merely to
create proposals.

## 10. Backend lowering

CPU, Metal, CUDA, and HIP consume the same semantic cells and canonical
addresses. Backends may differ in batching, tiling, command graphs, residency,
and synchronization, but not in model meaning or state transitions.

A backend must fail closed when required resources, geometry, mappings, launch,
completion, or status validation fail. Explicit all-CPU, all-GPU, and mixed modes
remain distinct operator choices; a faster mixed realization does not silently
replace requested all-GPU or all-CPU intent.

## 11. Service boundary

The generic service owns:

- authentication and request validation;
- model/process selection;
- session affinity and bounded queueing;
- HTTP/OpenAI framing and SSE delivery;
- explicit state export/import transport;
- process supervision and fatal recovery.

Native C owns the full token/session state machine. The server must not choose an
inference algorithm, sample tokens, construct a competing candidate trajectory,
write KV, or commit model state.

The production entry is `server/serve-launch.sh`. Model packages and recipes live
under `models/`.

## 12. Memory and failure boundary

A model memory limit is an all-inclusive current process-RSS ceiling. Resident
file-backed pages count. Mapping size, device allocation, macOS footprint,
compression, faults, and I/O are separate attribution values and cannot replace
the RSS verdict.

Identity, geometry, capacity, offset, mapping, resource, launch, synchronization,
lease, backend-status, memory-measurement, and teardown failures fail closed.
No response or state publication is allowed after fatal or partially mutating
failure.

## 13. Source map

| Area | Primary source |
|---|---|
| Public engine interfaces | `include/salt/` |
| Model-neutral execution/state/resources | `src/` |
| Physical backends | `src/gpu_metal.m`, `src/gpu_cuda.cu`, `src/gpu_hip.cpp`, `src/gpu_stub.c` |
| Model packages and recipes | `models/` |
| Generic serving | `server/` |
| Package preparation and bounded checks | `tools/` |

Runtime source and checked-in model recipes are operational authority. This file
defines design ownership; it does not contain benchmark, experiment, or release
history.
