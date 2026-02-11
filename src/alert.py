import threading
import os

alert_playing = False

def play_alert():
    global alert_playing
    if not alert_playing and os.path.exists(ALERT_SOUND):
        alert_playing = True
        try:
            from playsound import playsound
            playsound(ALERT_SOUND)
        except:
            pass
        alert_playing = False