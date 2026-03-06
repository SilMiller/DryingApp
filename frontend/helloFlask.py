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
    values = data["data"]  # 2D list: [case][range]

    result = my_function(values)
    return jsonify({"result": result})

def my_function(values):
    """
    values[case_idx][range_idx]
    e.g. values[0] = all range values for case 1
         values[1][2] = case 2, range 3
    """
    # Example: sum each case
    return [sum(case) for case in values]

if __name__ == "__main__":
    app.run(debug=True)