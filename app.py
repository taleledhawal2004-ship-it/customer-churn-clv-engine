from flask import Flask, render_template_string, request
import joblib
import numpy as np

app = Flask(__name__)

# Load Models
churn_model = joblib.load('churn_model.pkl')
clv_model = joblib.load('clv_model.pkl')

HTML_DASHBOARD = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Intelligence & Churn Forecasting Platform</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        :root {
            --bg-base: #0a0e17;
            --card-bg: #141b2d;
            --accent-cyan: #06b6d4;
            --accent-green: #10b981;
            --accent-red: #ef4444;
            --text-main: #f8fafc;
            --text-sub: #94a3b8;
            --border: #1f293d;
        }

        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: var(--bg-base); color: var(--text-main); margin: 0; padding: 25px; }
        .wrapper { max-width: 1050px; margin: 0 auto; }
        .header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 25px; }
        .header h1 { margin: 0; font-size: 1.8rem; color: var(--accent-cyan); }
        .header p { margin: 4px 0 0 0; color: var(--text-sub); font-size: 0.88rem; }
        .badge-enterprise { background: #1e293b; border: 1px solid var(--accent-cyan); color: var(--accent-cyan); padding: 6px 14px; border-radius: 20px; font-size: 0.8rem; font-weight: bold; }

        .main-grid { display: grid; grid-template-columns: 1.1fr 1fr; gap: 25px; }
        @media (max-width: 900px) { .main-grid { grid-template-columns: 1fr; } }

        .panel { background: var(--card-bg); border-radius: 12px; border: 1px solid var(--border); padding: 22px; box-shadow: 0 10px 30px rgba(0,0,0,0.5); }
        .panel-heading { font-size: 1.05rem; font-weight: 600; color: var(--accent-cyan); border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 18px; }

        .form-row { margin-bottom: 16px; }
        .form-row label { display: block; font-size: 0.8rem; text-transform: uppercase; color: var(--text-sub); font-weight: 600; margin-bottom: 5px; }
        .slider-wrap { display: flex; justify-content: space-between; font-size: 0.85rem; color: var(--accent-cyan); font-weight: bold; }
        input[type="range"] { width: 100%; accent-color: var(--accent-cyan); cursor: pointer; margin-top: 5px; }
        input[type="text"] { width: 100%; padding: 10px; border-radius: 6px; background: #0b1120; border: 1px solid var(--border); color: #fff; box-sizing: border-box; }

        .btn-predict { width: 100%; padding: 14px; background: linear-gradient(135deg, #06b6d4, #3b82f6); border: none; border-radius: 8px; color: #fff; font-weight: bold; font-size: 1rem; cursor: pointer; margin-top: 10px; }
        
        .metric-banner { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 20px; }
        .kpi-card { background: #0b1120; border: 1px solid var(--border); border-radius: 10px; padding: 16px; text-align: center; }
        .kpi-label { font-size: 0.75rem; color: var(--text-sub); text-transform: uppercase; font-weight: 600; }
        .kpi-val { font-size: 1.9rem; font-weight: 800; margin: 8px 0 4px 0; }
        .churn-risk-low { color: var(--accent-green); }
        .churn-risk-high { color: var(--accent-red); }

        .retention-plan { background: #0b1120; border-left: 4px solid var(--accent-cyan); border-radius: 6px; padding: 14px; margin-top: 18px; }
        .retention-plan h4 { margin: 0 0 6px 0; font-size: 0.9rem; color: var(--text-main); }
        .retention-plan p { margin: 0; font-size: 0.83rem; color: var(--text-sub); line-height: 1.4; }
    </style>
</head>
<body>

<div class="wrapper">
    <div class="header">
        <div>
            <h1><i class="fa-solid fa-brain"></i> Customer Intelligence & Valuation Platform</h1>
            <p>Production Machine Learning System for Churn Risk Classification & CLV Forecasting</p>
        </div>
        <div class="badge-enterprise">Production Grade</div>
    </div>

    <div class="main-grid">
        <div class="panel">
            <div class="panel-heading">Customer Behavioral Metrics</div>
            <form method="POST" action="/predict">
                <div class="form-row">
                    <label>Customer Identifier / Name</label>
                    <input type="text" name="customer_name" value="{{ customer_name or 'Nexus Corp' }}" required>
                </div>

                <div class="form-row">
                    <div class="slider-wrap"><label>Tenure (Months)</label><span id="val-tenure">{{ tenure or 18 }}</span></div>
                    <input type="range" min="1" max="48" value="{{ tenure or 18 }}" name="tenure" oninput="document.getElementById('val-tenure').innerText = this.value">
                </div>

                <div class="form-row">
                    <div class="slider-wrap"><label>Monthly Spend (₹)</label><span id="val-spend">{{ spend or 6500 }}</span></div>
                    <input type="range" min="500" max="15000" step="100" value="{{ spend or 6500 }}" name="spend" oninput="document.getElementById('val-spend').innerText = this.value">
                </div>

                <div class="form-row">
                    <div class="slider-wrap"><label>Total Lifetime Orders</label><span id="val-orders">{{ orders or 32 }}</span></div>
                    <input type="range" min="1" max="100" value="{{ orders or 32 }}" name="orders" oninput="document.getElementById('val-orders').innerText = this.value">
                </div>

                <div class="form-row">
                    <div class="slider-wrap"><label>Support Escalation Tickets</label><span id="val-tickets">{{ tickets or 2 }}</span></div>
                    <input type="range" min="0" max="12" value="{{ tickets or 2 }}" name="tickets" oninput="document.getElementById('val-tickets').innerText = this.value">
                </div>

                <div class="form-row">
                    <div class="slider-wrap"><label>Discount Usage (%)</label><span id="val-discount">{{ discount or 15 }}</span></div>
                    <input type="range" min="0" max="80" value="{{ discount or 15 }}" name="discount" oninput="document.getElementById('val-discount').innerText = this.value">
                </div>

                <div class="form-row">
                    <div class="slider-wrap"><label>Days Since Last Purchase</label><span id="val-recency">{{ recency or 24 }}</span></div>
                    <input type="range" min="1" max="180" value="{{ recency or 24 }}" name="recency" oninput="document.getElementById('val-recency').innerText = this.value">
                </div>

                <button type="submit" class="btn-predict">Run AI Risk & Valuation Pipeline</button>
            </form>
        </div>

        <div class="panel">
            <div class="panel-heading">Real-time Predictive Insights</div>

            {% if prediction_done %}
            <div style="margin-bottom: 18px;">
                <div style="font-size: 1.15rem; font-weight: bold; color: #fff;">{{ customer_name }}</div>
                <div style="font-size: 0.8rem; color: var(--text-sub);">Behavioral Data Profile Processed</div>
            </div>

            <div class="metric-banner">
                <div class="kpi-card">
                    <div class="kpi-label">Churn Risk Probability</div>
                    <div class="kpi-val {% if churn_prob > 50 %}churn-risk-high{% else %}churn-risk-low{% endif %}">
                        {{ churn_prob }}%
                    </div>
                    <div style="font-size: 0.75rem; color: var(--text-sub);">
                        {% if churn_prob > 50 %}⚠️ High Flight Risk{% else %}✅ Stable Retention{% endif %}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Predicted CLV</div>
                    <div class="kpi-val" style="color: var(--accent-cyan);">
                        ₹ {{ predicted_clv }}
                    </div>
                    <div style="font-size: 0.75rem; color: var(--text-sub);">Estimated Lifecycle Value</div>
                </div>
            </div>

            <div class="retention-plan">
                <h4>Recommended Strategy:</h4>
                <p>
                    {% if churn_prob > 50 %}
                        High likelihood of churn detected. Trigger priority account management intervention immediately.
                    {% else %}
                        Customer displays healthy retention stability. Enroll in VIP Tier program.
                    {% endif %}
                </p>
            </div>
            {% else %}
            <div style="text-align: center; padding: 80px 20px; color: var(--text-sub);">
                <p>Adjust the behavioral sliders on the left and submit the pipeline to generate real-time Machine Learning forecasts.</p>
            </div>
            {% endif %}
        </div>
    </div>
</div>

</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_DASHBOARD)

@app.route('/predict', methods=['POST'])
def predict():
    customer_name = request.form.get('customer_name', 'Account')
    tenure = float(request.form['tenure'])
    spend = float(request.form['spend'])
    orders = float(request.form['orders'])
    tickets = float(request.form['tickets'])
    discount = float(request.form['discount'])
    recency = float(request.form['recency'])

    features = np.array([[tenure, spend, orders, tickets, discount, recency]])

    churn_prob = round(churn_model.predict_proba(features)[0][1] * 100, 1)
    predicted_clv = f"{round(clv_model.predict(features)[0]):,}"

    return render_template_string(
        HTML_DASHBOARD,
        prediction_done=True,
        customer_name=customer_name,
        tenure=int(tenure),
        spend=int(spend),
        orders=int(orders),
        tickets=int(tickets),
        discount=int(discount),
        recency=int(recency),
        churn_prob=churn_prob,
        predicted_clv=predicted_clv
    )

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)