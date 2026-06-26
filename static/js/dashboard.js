const video =
document.getElementById(
    "video"
);

const canvas =
document.getElementById(
    "canvas"
);

const ctx =
canvas.getContext("2d");

// ======================
// RESULT ELEMENT
// ======================

const predictionEl =
document.getElementById(
    "prediction"
);

const confidenceEl =
document.getElementById(
    "confidence"
);

const fpsEl =
document.getElementById(
    "fps"
);

const modeTextEl =
document.getElementById(
    "modeText"
);

// ======================
// WORD ELEMENT
// ======================

const frameCountEl =
document.getElementById(
    "frameCount"
);

const progressBar =
document.getElementById(
    "progressBar"
);

const wordProgressCard =
document.getElementById(
    "wordProgressCard"
);

const historyEl =
document.getElementById(
    "history"
);

let lastHistory = "";

// awalnya hidden
wordProgressCard.style.display =
"none";

// ======================
// BUTTON
// ======================

const btnHuruf =
document.getElementById(
    "btnHuruf"
);

const btnAngka =
document.getElementById(
    "btnAngka"
);

const btnKata =
document.getElementById(
    "btnKata"
);

// ======================
// STATE
// ======================

let mode = "huruf";

let prevTime =
performance.now();

let lastCapture = 0;

let isPredicting = false;
function addHistory(text){

    if(
        !text ||
        text === "-" ||
        text === "Menunggu" ||
        text === "Tidak Dikenali" ||
        text === "ERROR"
    ){
        return;
    }

    if(
        text === lastHistory
    ){
        return;
    }

    lastHistory = text;

    const li =
    document.createElement(
        "li"
    );

    const time =
    new Date()
    .toLocaleTimeString(
        "id-ID"
    );

    li.innerText =
    `${time} → ${text}`;

    historyEl.prepend(
        li
    );

    while(
        historyEl.children.length > 10
    ){
        historyEl.removeChild(
            historyEl.lastChild
        );
    }
}

// ======================
// MODE BUTTON
// ======================

btnHuruf.onclick = () => {

    mode = "huruf";

    modeTextEl.innerText =
    "Huruf";

    btnHuruf.classList.add(
        "active"
    );

    btnAngka.classList.remove(
        "active"
    );

    btnKata.classList.remove(
        "active"
    );

    wordProgressCard.style.display =
    "none";

    predictionEl.innerText =
    "-";

    confidenceEl.innerText =
    "0%";
};

btnAngka.onclick = () => {

    mode = "angka";

    modeTextEl.innerText =
    "Angka";

    btnHuruf.classList.remove(
        "active"
    );

    btnAngka.classList.add(
        "active"
    );

    btnKata.classList.remove(
        "active"
    );

    wordProgressCard.style.display =
    "none";

    predictionEl.innerText =
    "-";

    confidenceEl.innerText =
    "0%";
};

btnKata.onclick = async () => {

    mode = "kata";

    modeTextEl.innerText =
    "Kata";

    btnHuruf.classList.remove(
        "active"
    );

    btnAngka.classList.remove(
        "active"
    );

    btnKata.classList.add(
        "active"
    );

    wordProgressCard.style.display =
    "block";

    await fetch(
        "/reset_sequence",
        {
            method:"POST"
        }
    );

    predictionEl.innerText =
    "-";

    confidenceEl.innerText =
    "0%";

    frameCountEl.innerText =
    "0 / 30";

    progressBar.style.width =
    "0%";
};

// ======================
// MEDIAPIPE
// ======================

const hands = new Hands({

    locateFile:(file)=>{

        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;

    }

});

hands.setOptions({

    maxNumHands:2,

    modelComplexity:0,

    minDetectionConfidence:0.7,

    minTrackingConfidence:0.7

});

hands.onResults(
    onResults
);

// ======================
// RESULT
// ======================

async function onResults(results){

    canvas.width =
    video.videoWidth;

    canvas.height =
    video.videoHeight;

    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    ctx.drawImage(
        results.image,
        0,
        0,
        canvas.width,
        canvas.height
    );

    // ======================
    // FPS
    // ======================

    const now =
    performance.now();

    const fps =
    Math.round(
        1000 /
        (now - prevTime)
    );

    prevTime = now;

    fpsEl.innerText =
    "FPS : " + fps;

    // ======================
    // NO HAND
    // ======================

    if(
        !results.multiHandLandmarks ||
        results.multiHandLandmarks.length === 0
    ){

        if(mode === "kata"){

            predictionEl.innerText =
            "-";

            confidenceEl.innerText =
            "0%";

            frameCountEl.innerText =
            "0 / 30";

            progressBar.style.width =
            "0%";

            fetch(
                "/reset_sequence",
                {
                    method:"POST"
                }
            );
        }

        return;
    }

    // ======================
    // DRAW LANDMARK
    // ======================

    for(
        const landmarks of
        results.multiHandLandmarks
    ){

        drawConnectors(

            ctx,

            landmarks,

            HAND_CONNECTIONS,

            {
                color:"#00FFFF",
                lineWidth:3
            }

        );

        drawLandmarks(

            ctx,

            landmarks,

            {
                color:"#FF00FF",
                radius:3
            }

        );
    }

    // ======================
    // MODE ANGKA
    // ======================

    if(mode === "angka"){

        const hand =
        results.multiHandLandmarks[0];

        let features = [];

        hand.forEach(lm=>{

            features.push(lm.x);
            features.push(lm.y);
            features.push(lm.z);

        });

        sendPredict(
            features
        );

        return;
    }

    // ======================
    // MODE HURUF
    // ======================

    if(mode === "huruf"){

        let features = [];

        let leftHand = null;
        let rightHand = null;

        for(
            let i = 0;
            i < results.multiHandLandmarks.length;
            i++
        ){

            let label =
            "Right";

            if(
                results.multiHandedness &&
                results.multiHandedness[i]
            ){

                const handInfo =
                results.multiHandedness[i];

                if(handInfo.label){

                    label =
                    handInfo.label;

                }
                else if(
                    handInfo.classification &&
                    handInfo.classification.length > 0
                ){

                    label =
                    handInfo
                    .classification[0]
                    .label;
                }
            }

            if(
                label === "Left"
            ){

                leftHand =
                results.multiHandLandmarks[i];

            }else{

                rightHand =
                results.multiHandLandmarks[i];
            }
        }

        if(leftHand){

            leftHand.forEach(lm=>{

                features.push(lm.x);
                features.push(lm.y);
                features.push(lm.z);

            });

        }else{

            features.push(
                ...Array(63).fill(0)
            );
        }

        if(rightHand){

            rightHand.forEach(lm=>{

                features.push(lm.x);
                features.push(lm.y);
                features.push(lm.z);

            });

        }else{

            features.push(
                ...Array(63).fill(0)
            );
        }

        sendPredict(
            features
        );

        return;
    }

    // ======================
    // MODE KATA
    // ======================

    if(mode === "kata"){

        const nowTime =
        Date.now();

        if(
            nowTime - lastCapture < 200
        ){
            return;
        }

        lastCapture =
        nowTime;

        let features = [];

        for(
            const hand of
            results.multiHandLandmarks
        ){

            hand.forEach(lm=>{

                features.push(lm.x);
                features.push(lm.y);
                features.push(lm.z);

            });

        }

        while(
            features.length < 126
        ){

            features.push(
                0,
                0,
                0
            );
        }

        features =
        features.slice(
            0,
            126
        );

        sendPredict(
            features
        );
    }
}

// ======================
// API
// ======================

async function sendPredict(
    landmarks
){

    if(
        isPredicting
    ){
        return;
    }

    isPredicting = true;

    try{

        const response =
        await fetch(

            "/predict",

            {

                method:"POST",

                headers:{
                    "Content-Type":
                    "application/json"
                },

                body:JSON.stringify({

                    mode:mode,

                    landmarks:landmarks

                })

            }

        );

        const data =
        await response.json();

        predictionEl.innerText =
        data.prediction || "-";

        confidenceEl.innerText =
        (data.confidence || 0)
        + "%";

        addHistory(
            data.prediction
        );

        if(
            mode === "kata"
        ){

            const frame =
            data.frame || 0;

            frameCountEl.innerText =
            frame + " / 30";

            progressBar.style.width =
            (
                frame / 30 * 100
            ) + "%";
        }

    }
    catch(error){

        console.log(
            error
        );

    }
    finally{

        isPredicting =
        false;
    }
}

// ======================
// CAMERA
// ======================

const camera =
new Camera(

    video,

    {

        onFrame:
        async()=>{

            await hands.send({

                image:video

            });

        },

        width:640,

        height:480

    }

);

camera.start();