import sys
from pathlib import Path

# this is needed so we can resolve the imports correctly
# as we are using modules outside of our scripts' folders
workingDir = Path.cwd()
scriptDir = Path(__file__).parent
grpc_orc_dir = scriptDir.joinpath('protos_py')

sys.path.append(str(Path('..').resolve()))
sys.path.append(str(scriptDir.resolve()))
sys.path.append(str(scriptDir.joinpath('..').resolve()))
sys.path.append(str(grpc_orc_dir.resolve()))