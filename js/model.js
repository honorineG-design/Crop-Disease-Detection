const CROP = {
  relu(x) { return Math.max(0, x); },
  softmax(arr) {
    const max = Math.max(...arr);
    const exps = arr.map(v => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(v => v / sum);
  },
  forward(input) {
    let activations = [...input];
    for (let layer = 0; layer < MODEL_DATA.weights.length; layer++) {
      const w = MODEL_DATA.weights[layer];
      const b = MODEL_DATA.biases[layer];
      const next = [];
      for (let j = 0; j < b.length; j++) {
        let s = b[j];
        for (let i = 0; i < activations.length; i++) {
          s += activations[i] * w[i][j];
        }
        next.push(layer === MODEL_DATA.weights.length - 1 ? s : this.relu(s));
      }
      activations = next;
    }
    return this.softmax(activations);
  },
  preprocess(pixels) {
    const norm = pixels.map(p => p / 255.0);
    const scaled = norm.map((v, i) => (v - MODEL_DATA.scaler_mean[i]) / MODEL_DATA.scaler_scale[i]);
    return scaled;
  },
  predictFromCanvas(canvas) {
    const ctx = canvas.getContext('2d');
    const imgData = ctx.getImageData(0, 0, MODEL_DATA.img_size, MODEL_DATA.img_size);
    const pixels = [];
    for (let i = 0; i < imgData.data.length; i += 4) {
      const r = imgData.data[i], g = imgData.data[i + 1], b = imgData.data[i + 2];
      pixels.push(r, g, b);
    }
    const input = this.preprocess(pixels);
    const probs = this.forward(input);
    const predicted = probs.indexOf(Math.max(...probs));
    return {
      disease: MODEL_DATA.classes[predicted],
      classIndex: predicted,
      probabilities: probs,
      rawPixels: pixels
    };
  },
  getTreatment(disease) {
    const treatments = {
      'Healthy_Maize': { status: 'Healthy', action: 'No treatment needed. Continue regular monitoring and good agronomic practices.', prevention: 'Maintain proper spacing, adequate fertilization, and regular scouting.' },
      'Maize_Northern_Leaf_Blight': { status: 'Diseased', action: 'Apply fungicides (Mancozeb or Azoxystrobin) at first sign of infection. Remove and destroy infected leaves.', prevention: 'Use resistant varieties, crop rotation with non-host crops, and avoid overhead irrigation.' },
      'Healthy_Cassava': { status: 'Healthy', action: 'No treatment needed. Monitor regularly for pests and diseases.', prevention: 'Use certified disease-free cuttings, maintain field hygiene.' },
      'Cassava_Mosaic_Disease': { status: 'Diseased', action: 'Remove and destroy infected plants immediately. Use disease-free planting material. Control whitefly vector with neem oil or appropriate insecticides.', prevention: 'Plant resistant varieties, rogue out infected plants early, establish windbreaks.' },
      'Coffee_Leaf_Rust': { status: 'Diseased', action: 'Apply copper-based fungicides or systemic fungicides (Triadimefon). Prune affected branches to improve air circulation.', prevention: 'Plant rust-resistant varieties, maintain proper shade levels, prune regularly for airflow.' },
      'Bean_Angular_Leaf_Spot': { status: 'Diseased', action: 'Apply copper hydroxide or Mancozeb fungicides. Remove infected plant debris after harvest.', prevention: 'Use certified disease-free seeds, practice crop rotation, avoid working in wet fields.' },
      'Banana_Black_Sigatoka': { status: 'Diseased', action: 'Apply systemic fungicides (Propiconazole or Tebuconazole) mixed with oil. Remove older infected leaves regularly (deleafing).', prevention: 'Use resistant cultivars, maintain proper spacing, remove affected leaves every 7-14 days.' },
      'Sweet_Potato_Virus': { status: 'Diseased', action: 'No cure available. Remove and destroy infected plants to prevent spread. Use virus-free planting material.', prevention: 'Use certified virus-free vines, control aphid vectors with reflective mulch or insecticides, rogue out infected plants early.' }
    };
    return treatments[disease] || { status: 'Unknown', action: 'Consult a local agricultural extension officer for diagnosis and treatment.', prevention: 'Practice integrated pest management and crop rotation.' };
  }
};
