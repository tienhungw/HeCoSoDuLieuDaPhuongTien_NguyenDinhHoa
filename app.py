from flask import Flask, request, render_template_string, send_from_directory
import os
from werkzeug.utils import secure_filename

from DPT import CLEANED_DATASET_PATH

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ===== HTML TEMPLATE =====
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Animal Sound Search</title>
    <style>
        body {
            margin: 0;
            font-family: 'Segoe UI', Tahoma, sans-serif;
            background: linear-gradient(135deg, #667eea, #764ba2);
            height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
        }

        .container {
            background: white;
            padding: 30px 40px;
            border-radius: 15px;
            width: 800px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            text-align: center;
        }

        h2 {
            margin-bottom: 20px;
            color: #333;
        }

        form {
            margin-bottom: 20px;
        }

        input[type="file"] {
            margin-right: 10px;
        }

        button {
            padding: 8px 18px;
            border: none;
            border-radius: 8px;
            background: #667eea;
            color: white;
            cursor: pointer;
            transition: 0.3s;
        }

        button:hover {
            background: #5a67d8;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }

        th {
            background: #667eea;
            color: white;
            padding: 10px;
        }

        td {
            padding: 10px;
            border-bottom: 1px solid #ddd;
        }

        tr:hover {
            background: #f5f5f5;
        }

        audio {
            width: 250px;
        }
    </style>
</head>

<body>

<div class="container">
    <h2>HỆ THỐNG TÌM KIẾM TIẾNG ĐỘNG VẬT</h2>

    <form method="POST" enctype="multipart/form-data">
        <input type="file" name="file" required>
        <button type="submit">Tìm kiếm</button>
    </form>

    {% if results %}
        <h3>Kết quả gần nhất:</h3>
        <table>
            <tr>
                <th>#</th>
                <th>Tên file</th>
                <th>Distance</th>
                <th>Nghe</th>
            </tr>

            {% for r in results %}
            <tr>
                <td>{{ loop.index }}</td>
                <td>{{ r[0] }}</td>
                <td>{{ "%.5f"|format(r[1]) }}</td>
                <td>
                    <audio controls>
                        <source src="/audio/{{ r[0] }}" type="audio/wav">
                    </audio>
                </td>
            </tr>
            {% endfor %}
        </table>
    {% endif %}
</div>

</body>
</html>
"""


# ===== ROUTE =====
@app.route("/", methods=["GET", "POST"])
def index():
    results = None

    if request.method == "POST":
        file = request.files["file"]

        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            results = search_audio_return(filepath)

    return render_template_string(HTML, results=results)


# ===== SERVE AUDIO =====
@app.route("/audio/<filename>")
def audio(filename):
    return send_from_directory(CLEANED_DATASET_PATH, filename)


# ===== SEARCH WRAPPER =====
def search_audio_return(input_file_path):
    import sqlite3
    import numpy as np
    from DPT import extract_segments, DB_PATH

    input_segs = extract_segments(input_file_path)
    if not input_segs:
        return []

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM Segments")
    db_rows = cursor.fetchall()
    conn.close()

    min_distances = {}

    for in_vec in input_segs:
        for row in db_rows:
            label = row[0]
            db_vec = np.array(row[1:], dtype=np.float64)

            diff = (in_vec - db_vec) / (db_vec + 1e-10)
            dist = np.linalg.norm(diff)

            if label not in min_distances or dist < min_distances[label]:
                min_distances[label] = dist

    results = sorted(min_distances.items(), key=lambda x: x[1])

    return results[:5]


if __name__ == "__main__":
    app.run(debug=True)