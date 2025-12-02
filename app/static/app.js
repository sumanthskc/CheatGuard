let ws;
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const logs = document.getElementById("logs");

let ctx = canvas.getContext("2d");

document.getElementById("startBtn").onclick = async () => {
    let stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;

    ws = new WebSocket("ws://" + window.location.host + "/ws/stream");

    ws.onmessage = (msg) => {
        let data = JSON.parse(msg.data);

        let img = new Image();
        img.src = "data:image/jpeg;base64," + data.frame;
        img.onload = () => {
            canvas.width = img.width;
            canvas.height = img.height;
            ctx.drawImage(img, 0, 0);
        };

        data.detections.forEach(det => {
            let div = document.createElement("div");
            div.textContent = `${det.class_name} (${det.confidence})`;
            logs.prepend(div);
        });
    };

    function sendFrames() {
        if (!ws || ws.readyState !== 1) return;
        ctx.drawImage(video, 0, 0, 640, 480);
        canvas.toBlob(blob => blob.arrayBuffer().then(buf => ws.send(buf)), "image/jpeg", 0.8);
        requestAnimationFrame(sendFrames);
    }

    sendFrames();
};

document.getElementById("stopBtn").onclick = () => {
    ws?.close();
    video.srcObject.getTracks().forEach(t => t.stop());
};


document.getElementById("uploadBtn").onclick = async () => {
    let file = document.getElementById("videoFile").files[0];
    let form = new FormData();
    form.append("file", file);

    let res = await fetch("/detect-video", { method: "POST", body: form });
    let data = await res.json();

    document.getElementById("output").textContent = JSON.stringify(data, null, 2);
};
