# Upstream provenance

Imported on 2026-12-17 from https://github.com/rfdetoni/RustingStrata at
`17ee1277dbd792b0b070b016f5e3f20f67efed6e` (version 1.8.5). The original
project was authored by Vasyl Trefilov. Uses RustingStrata by Vasyl Trefilov.
The imported commit is retained locally as `refs/remotes/upstream/imported`.

The initial destination commit was `981f83905fdf0d2777dc83d499b18680ce816558`;
its `.gitignore` was preserved. Uncommitted changes in the source checkout were
copied into this independent working tree. The original checkout is unchanged.
Future upstream fixes should be reviewed and incorporated selectively, retaining
the license and attribution. No endorsement or change of license is implied.

This is an incomplete migration: the Cargo package, binary, model directory,
expert cache directory and model-test environment variable have been renamed;
other paths, settings, installer and server retain upstream behavior. Old data
is neither read nor deleted from the former default model and cache directories;
configure models explicitly or copy approved files yourself. Derived profiles
and calibration are regenerated under the new cache directory. Do not deploy
this checkout as KITT Inference.

`KITT_INFERENCE_API_KEY`, `KITT_INFERENCE_ALLOWED_HOSTS`,
`KITT_INFERENCE_WARMUP`, `KITT_INFERENCE_NVRTC`, `KITT_INFERENCE_MCP`, and
`KITT_INFERENCE_TEST_BACKENDS` replace their `STRATA_` equivalents; old values
are not read. The default limit on open connections is now 32. Other upstream
environment variables remain until their consumers and GPU compile-time macros
can be audited separately.

Prometheus metric names now start with `kitt_inference_` instead of `strata_`;
update dashboards and alerts when switching binaries.

`GET /health` now reports process liveness only, including when no model is
loaded. `GET /v1/status` requires the inference credential when configured and
reports the current model state without waking it. This status response is
preliminary: unmeasured rates are null, and it does not imply that discovery or
the session protocol is operational. The persistent server UUID is stored in a
private state directory; the boot UUID is regenerated on each start. Use distinct
absolute `--state-dir` paths for independent servers on one host. The flag
overrides `KITT_INFERENCE_STATE_DIR`, then `XDG_STATE_HOME`, then the user's
default state directory. Preserve `server-id` when migrating an installation.
The running process holds an exclusive lock on that file: a second server must
use a different state directory and cannot accidentally reuse the same ID.
On Unix the state directory and identity file are checked for private mode bits;
Windows ACL enforcement has not yet been validated and remains an open item.

`/v1/models` lists only the current configured model. It no longer enumerates
other files for administrative keys, and `/props` does not expose model paths.
Inference requests naming a different model now return `model_not_found` and do
not cause an implicit load. A request whose named model changes while queued is
rejected with `model_changed`. Router users must explicitly select a model
before issuing inference; omitted model names continue to use the current one.
The transport scans the JSON body once for the requested model before queuing;
the model owner checks the retained name again after queueing. The latency cost
of this additional scan has not been measured.

Until TLS is implemented, the inference listener rejects non-loopback bind
addresses, even when a key is configured. This intentionally breaks upstream
plaintext LAN deployments. Do not bypass this restriction with a proxy and
assume it provides the planned client identity or session isolation.
Rollback consists of discarding this working tree; operator data in the source
checkout is not migrated or deleted.

The upstream tag-triggered workflow automatically published releases and was
removed from the imported tree. A verified, operator-triggered packaging
workflow still needs to be implemented before any distribution.
