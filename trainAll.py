import joblib

from depression import trainDepression
from health import trainHealth
from stress import trainStress

joblib.dump(trainHealth(), "models/health.pkl", compress=3)
joblib.dump(trainDepression(), "models/depression.pkl", compress=3)
joblib.dump(trainStress(), "models/stress.pkl", compress=3)
print("TRAINING DONE.")
