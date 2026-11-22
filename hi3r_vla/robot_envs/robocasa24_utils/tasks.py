"""Original 24-task suite; horizons are from the RoboCasa v0.2 registry."""

TASK_HORIZONS = {
    "PnPCounterToCab": 500, "PnPCabToCounter": 500,
    "PnPCounterToSink": 700, "PnPSinkToCounter": 500,
    "PnPCounterToMicrowave": 600, "PnPMicrowaveToCounter": 500,
    "PnPCounterToStove": 500, "PnPStoveToCounter": 500,
    "OpenSingleDoor": 500, "CloseSingleDoor": 500,
    "OpenDoubleDoor": 1000, "CloseDoubleDoor": 700,
    "OpenDrawer": 500, "CloseDrawer": 500,
    "TurnOnSinkFaucet": 500, "TurnOffSinkFaucet": 500, "TurnSinkSpout": 500,
    "TurnOnStove": 500, "TurnOffStove": 500,
    "CoffeeSetupMug": 600, "CoffeeServeMug": 600, "CoffeePressButton": 300,
    "TurnOnMicrowave": 500, "TurnOffMicrowave": 500,
}
TASKS = tuple(TASK_HORIZONS)
EVAL_LAYOUT_STYLE_IDS = ((1, 1), (2, 2), (4, 4), (6, 9), (7, 10))
CAMERAS = {"left": "robot0_agentview_left", "right": "robot0_agentview_right",
           "wrist": "robot0_eye_in_hand"}
