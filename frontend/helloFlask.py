from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

def multiply_values(temp, rh):
    """Multiply drying temperature by relative humidity."""
    return temp * rh

@app.route("/")
def index():
    return render_template("basic-gui.html")

@app.route("/compute", methods=["POST"])
def compute():
    data = request.get_json()
    temp = float(data["temp"])
    rh = float(data["rh"])
    result = multiply_values(temp, rh)
    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(debug=True)