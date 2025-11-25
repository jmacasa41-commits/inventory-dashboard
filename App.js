import React, { useState, useEffect } from "react";
import * as tf from "@tensorflow/tfjs";
import "./App.css";   // <<--- IMPORTANT

export default function InventoryPredictor() {
  const [products, setProducts] = useState([]);
  const [model, setModel] = useState(null);

  useEffect(() => {
    fetch("https://dummyjson.com/products?limit=100")
      .then(res => res.json())
      .then(data => {
        setProducts(
          data.products.map(p => ({
            name: p.title,
            current: Math.floor(Math.random() * 50),
            avgSales: Math.floor(Math.random() * 60),
            leadTime: Math.floor(Math.random() * 10) + 1,
            hidden: false,
            reorder: null
          }))
        );
      });

    const m = tf.sequential();
    m.add(tf.layers.dense({ inputShape: [3], units: 8, activation: "relu" }));
    m.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));

    m.compile({
      optimizer: "adam",
      loss: "binaryCrossentropy",
    });

    setModel(m);
  }, []);

  const trainAndPredict = async () => {
    const trainingData = tf.tensor2d([
      [20, 50, 3],
      [5, 30, 5],
      [15, 40, 4],
      [8, 60, 2],
    ]);

    const outputData = tf.tensor2d([[0], [1], [0], [1]]);

    await model.fit(trainingData, outputData, { epochs: 200 });

    const updated = products.map(p => {
      const inp = tf.tensor2d([[p.current, p.avgSales, p.leadTime]]);
      const res = model.predict(inp);
      return {
        ...p,
        reorder: res.dataSync()[0] > 0.5 ? "YES" : "NO"
      };
    });

    setProducts(updated);
  };


  return (
    <div className="container">
      <h2>Inventory Forecast Dashboard</h2>

      <p>
        Total products needing reorder:{" "}
        {products.filter(p => p.reorder === "YES").length}
      </p>

      {/* ACTION BTNS */}
      <button onClick={trainAndPredict}>Generate Forecast</button>

      <button
        onClick={() => {
          const sorted = [...products].sort((a,b)=> b.current - a.current);
          setProducts(sorted);
        }}
        style={{ marginLeft: 10 }}
      >
        Sort by Inventory Desc
      </button>

      <button
        onClick={() => {
          setProducts(prev =>
            prev.map(p => ({
              ...p,
              hidden: p.reorder !== "YES"
            }))
          );
        }}
        style={{ marginLeft: 10 }}
      >
        Show Reorder Only
      </button>

      <br /><br />

      {/* SEARCH */}
      <input
        type="text"
        placeholder="Search product…"
        onChange={(e) => {
          const text = e.target.value.toLowerCase();
          setProducts(prev =>
            prev.map(p => ({
              ...p,
              hidden: !p.name.toLowerCase().includes(text)
            }))
          );
        }}
      />

      {/* TABLE */}
      <table border={1} width="100%" style={{ marginTop: 20 }}>
        <thead>
          <tr>
            <th>Product Name</th>
            <th>Current Inventory Level</th>
            <th>Average Sales per Week</th>
            <th>Days to Replenish</th>
            <th>Reorder?</th>
          </tr>
        </thead>

        <tbody>
          {products.filter(p=>!p.hidden).map((p, i) => (
            <tr key={i}>
              <td>{p.name}</td>
              <td>{p.current}</td>
              <td>{p.avgSales}</td>
              <td>{p.leadTime}</td>
              <td style={{
                color: p.reorder === "YES" ? "red" : "green",
                fontWeight: "bold",
              }}>
                {p.reorder || "-"}
              </td>
            </tr>
          ))}
        </tbody>

      </table>
    </div>
  );
}
