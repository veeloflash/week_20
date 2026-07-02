async function loadDashboardData() {
  const response = await fetch('./data.json');
  const data = await response.json();

  document.getElementById('metrics').innerHTML = renderMetrics(data.metrics);
  document.getElementById('distribution').innerHTML = renderDistribution(data.summary.label_distribution);
  document.getElementById('error-analysis').innerHTML = renderErrors(data.error_analysis);
  document.getElementById('security').innerHTML = renderSecurity(data.security);
}

function renderMetrics(metrics) {
  return `
    <ul>
      <li>KNN Accuracy: ${metrics.knn.accuracy}</li>
      <li>Logistic Accuracy: ${metrics.logistic.accuracy}</li>
      <li>KNN F1: ${metrics.knn.f1}</li>
      <li>Logistic F1: ${metrics.logistic.f1}</li>
    </ul>
  `;
}

function renderDistribution(distribution) {
  return Object.entries(distribution).map(([label, count]) => `<div>${label}: ${count}</div>`).join('');
}

function renderErrors(errorAnalysis) {
  return Object.entries(errorAnalysis).map(([model, errors]) => `
    <div>
      <strong>${model.toUpperCase()}</strong>
      <ul>${errors.map(error => `<li>Index ${error.index}: predicted ${error.predicted} but expected ${error.actual}</li>`).join('')}</ul>
    </div>
  `).join('');
}

function renderSecurity(security) {
  return `
    <p><strong>Source:</strong> ${security.source}</p>
    <p><strong>Risk:</strong> ${security.risk}</p>
    <ul>${security.pollution_points.map(point => `<li>${point}</li>`).join('')}</ul>
    <ul>${security.protection_steps.map(step => `<li>${step}</li>`).join('')}</ul>
  `;
}

document.addEventListener('DOMContentLoaded', () => {
  loadDashboardData();

  document.querySelectorAll('.toggle-button').forEach(button => {
    button.addEventListener('click', () => {
      const targetId = button.getAttribute('data-target');
      document.querySelectorAll('.collapse-section').forEach(section => {
        section.classList.toggle('active', section.id === targetId);
      });
    });
  });
});
