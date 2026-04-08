from roboflow import Roboflow

rf = Roboflow(api_key="oAeWSNdXbX741IoDugSV")

project = rf.workspace("leafprojectworkspace-nru33").project("leaf_detection-m6dez")
dataset = project.version(1).download("yolov8")
