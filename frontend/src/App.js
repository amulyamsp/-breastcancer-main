import { useState } from "react";

function App() {
    const [file, setFile] = useState(null);
    const [result, setResult] = useState("");
    const [loading, setLoading] = useState(false);

    const sendData = async() => {
        try {
            setLoading(true);

            const formData = new FormData();

            if (file) {
                formData.append("file", file);
            }

            const features = [
                14.2, 20.3, 90.1, 600.5, 0.1,
                0, 1, 0, 1, 1
            ];

            formData.append("features", JSON.stringify(features));

            const res = await fetch("http://127.0.0.1:5001/predict", {
                method: "POST",
                body: formData,
            });

            const data = await res.json();

            if (data.result) {
                setResult(data.result);
            } else {
                setResult("❌ " + data.error);
            }

        } catch (err) {
            console.error(err);
            setResult("❌ Backend not reachable");
        } finally {
            setLoading(false);
        }
    };

    return ( <
        div style = {
            { textAlign: "center", marginTop: "50px" } } >
        <
        h1 > Cancer Detection System < /h1>

        <
        input type = "file"
        onChange = {
            (e) => setFile(e.target.files[0]) }
        />

        <
        br / >
        <
        br / >

        <
        button onClick = { sendData } > { loading ? "Analyzing..." : "Analyze" } <
        /button>

        <
        h2 > { result } < /h2> <
        /div>
    );
}

export default App;