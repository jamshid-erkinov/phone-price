const form = $("#form"), f = form.elements, CHOICES = { ram: [4, 6, 8, 12, 16], storage: [64, 128, 256, 512, 1024], chip: [12, 6, 4, 3, 2] };
const phone = { ram: 8, storage: 256, chip: 4 }, GROUPS = ["budget", "middle", "upper", "flagship"];
let report, turn = 0;
const taka = v => "৳" + num(v);

async function update() {
  const mine = ++turn, [battery, screen] = $$("output", form);
  $$("[data-name]").forEach(row => row.innerHTML = CHOICES[row.dataset.name].map(v => `<button type="button" data-v="${v}" aria-pressed="${phone[row.dataset.name] === v}">${v === 1024 ? t("tb") : v}</button>`).join(""));
  battery.textContent = `${num(+f.battery.value)} ${t("mah")}`; screen.textContent = `${num(+f.screen.value, 1)}″`;
  const r = await api("api/predict", { ...phone, brand: f.brand.value, battery: +f.battery.value, screen: +f.screen.value });
  if (mine !== turn) return;
  const i = GROUPS.indexOf(r.group), [a, b, c] = report.limits;
  $("#group").textContent = t(r.group);
  $("#money").textContent = [t("under", { n: taka(a) }), `${taka(a)} – ${taka(b)}`, `${taka(b)} – ${taka(c)}`, t("over", { n: taka(c) })][i];
  $$("#steps i").forEach((e, k) => e.className = k <= i ? "on" : "");
  $("#similar").innerHTML = r.similar.map(s => `<li><span>${s.name}, ${s.ram}/${s.storage}</span><b>${taka(s.price)}</b></li>`).join("");
}

form.onclick = e => { const b = e.target.closest("[data-v]"); if (b) { const name = b.parentNode.dataset.name; phone[name] = +b.dataset.v; update(); $(`[data-name=${name}] [data-v="${b.dataset.v}"]`).focus(); } };
form.oninput = update;
form.onsubmit = e => e.preventDefault();
start(r => { if (!report) f.brand.innerHTML = r.brands.map(b => `<option${b === "Samsung" ? " selected" : ""}>${b}</option>`).join(""); report = r; update(); });
