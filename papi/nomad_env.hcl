# DRAFT: start from a copy of etc/tools/ai4os-ai4life-loader/nomad.hcl and,
# in the `main` task, replace the AI4Life model variable with this env block.
# ${HF_MODEL}, ${HF_REVISION} and ${HF_TASK} are filled by the platform API
# (see papi_changes.py). The names on the left are the ones hfloader reads
# (hfloader/config.py).

    env {
      MODEL_NAME     = "${HF_MODEL}"     # Hugging Face model id
      MODEL_REVISION = "${HF_REVISION}"  # commit SHA, pins the exact files
      HF_TASK        = "${HF_TASK}"      # the task the model was checked for
      HF_HOME        = "/storage/hf-cache"
    }

# HF_HOME should be on storage shared by the deployments of a site (WP16),
# so each model is downloaded only once. Use the storage mount the platform
# already gives tools, or a host volume on the nodes:
#
#   volume "hf-cache" { type = "host"  source = "hf-cache"  read_only = false }
#   volume_mount      { volume = "hf-cache"  destination = "/storage/hf-cache" }
#
# The UI listens on port 80 and DEEPaaS on 5000, as in the AI4Life loader,
# so the same two Traefik services (ui-<uuid>, api-<uuid>) can be reused.
