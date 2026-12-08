#!/bin/sh
set -eu
retina_python="${RETINA_PYTHON:-python}"
retina_raw="${RETINA_DATA:-data/raw}"
run() {
  retina_name="$1"
  shift
  "$retina_python" -m retinaiq.train --raw "$retina_raw" --out "artifacts/runs/$retina_name" --mlflow "$@"
}
run majority --baseline majority
run clinical --baseline clinical
for backbone in mobile efficient resnet; do
  run "${backbone}-baseline" --backbone "$backbone"
  run "${backbone}-enhanced" --backbone "$backbone" --enhanced
  run "${backbone}-multimodal" --backbone "$backbone" --enhanced --multimodal
done
"$retina_python" -m retinaiq.select
