function startDetection() {
    fetch('/start_detection');
    document.getElementById("status").innerText = "Running";
}

function stopDetection() {
    fetch('/stop_detection');
    document.getElementById("status").innerText = "Stopped";
}

function stopAlarm() {
    fetch('/stop_alarm');
    alert("Alarm stopped");
}
