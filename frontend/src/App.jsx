import React, { useState } from "react";
import axios from "axios";

function App() {
  const [resp, setResp] = useState(null);

  const testPredict = async () => {
    const features = [0.1, 0.2, 0.3, 0.4, 0.5]; // ajustar
    const res = await axios.post("http://localhost:8000/predict", { features });
    setResp(res.data);
  };

  return (
    <div style={{ padding: 20 }}>
      <h1>Meteoro - Test predict</h1>
      <button onClick={testPredict}>Probar /predict</button>
      <pre>{JSON.stringify(resp, null, 2)}</pre>
    </div>
  );
}

export default App;
