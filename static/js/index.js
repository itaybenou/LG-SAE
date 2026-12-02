/* LG-SAE project page: looping videos, "Pause all", image carousel, BibTeX copy button. */
(function () {
  'use strict';

  var state = { paused: false };
  var each = function (list, fn) { Array.prototype.forEach.call(list, fn); };

  /* ------------------------------------------------ looping videos (play only while on screen) */
  var loops = document.querySelectorAll('video[data-loop]');

  function play(v) {
    var p = v.play();
    if (p && p.catch) {
      p.catch(function (err) {
        // Autoplay can be blocked (e.g. iOS Low Power Mode); show controls so the video can still be started.
        if (err && err.name === 'NotAllowedError') v.controls = true;
      });
    }
  }

  function update(v) {
    if (v.__visible && !state.paused) play(v); else v.pause();
  }

  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        e.target.__visible = e.isIntersecting;
        update(e.target);
      });
    });
    each(loops, function (v) { io.observe(v); });
  } else {
    each(loops, function (v) { v.__visible = true; });
  }

  /* ------------------------------------------------ carousel */
  function carousel(root) {
    var slides = root.querySelectorAll('.slide');
    var dots = root.querySelectorAll('.carousel-dots button');
    var delay = parseInt(root.getAttribute('data-interval'), 10) || 6000;
    var index = 0, timer = 0, hover = false, x0 = null;

    function show(n) {
      index = (n + slides.length) % slides.length;
      each(slides, function (s, i) { s.classList.toggle('is-active', i === index); });
      each(dots, function (d, i) { d.setAttribute('aria-current', i === index ? 'true' : 'false'); });
    }
    function schedule() {
      clearTimeout(timer);
      if (!hover && !state.paused) timer = setTimeout(function () { show(index + 1); schedule(); }, delay);
    }
    function go(n) { show(n); schedule(); }

    root.querySelector('.carousel-btn.prev').addEventListener('click', function () { go(index - 1); });
    root.querySelector('.carousel-btn.next').addEventListener('click', function () { go(index + 1); });
    each(dots, function (d, i) { d.addEventListener('click', function () { go(i); }); });
    root.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowLeft') go(index - 1);
      else if (e.key === 'ArrowRight') go(index + 1);
    });
    root.addEventListener('mouseenter', function () { hover = true; schedule(); });
    root.addEventListener('mouseleave', function () { hover = false; schedule(); });
    root.addEventListener('touchstart', function (e) { x0 = e.touches[0].clientX; }, { passive: true });
    root.addEventListener('touchend', function (e) {
      if (x0 === null) return;
      var dx = e.changedTouches[0].clientX - x0;
      x0 = null;
      if (Math.abs(dx) > 40) go(index + (dx < 0 ? 1 : -1));
    });

    show(0);
    schedule();
    return { refresh: schedule };
  }
  var carousels = Array.prototype.map.call(document.querySelectorAll('.carousel'), carousel);

  /* ------------------------------------------------ "Pause all" (looping videos + carousel) */
  var toggle = document.getElementById('toggle-play');
  if (toggle) {
    toggle.addEventListener('click', function () {
      state.paused = !state.paused;
      toggle.textContent = state.paused ? 'Play all' : 'Pause all';
      toggle.setAttribute('aria-pressed', state.paused ? 'true' : 'false');
      each(loops, update);
      carousels.forEach(function (c) { c.refresh(); });
    });
  }

  /* ------------------------------------------------ BibTeX copy button */
  each(document.querySelectorAll('[data-copy]'), function (b) {
    var label = b.textContent, timer = 0;
    function flash(text) {
      b.textContent = text;
      clearTimeout(timer);
      timer = setTimeout(function () { b.textContent = label; }, 1800);
    }
    b.addEventListener('click', function () {
      var src = document.getElementById(b.getAttribute('data-copy'));
      if (!src) return;
      function fallback() {
        var range = document.createRange(), sel = window.getSelection();
        range.selectNodeContents(src);
        sel.removeAllRanges();
        sel.addRange(range);
        var ok = false;
        try { ok = document.execCommand('copy'); } catch (err) {}
        if (ok) { sel.removeAllRanges(); flash('Copied'); } else flash('Press Ctrl+C');
      }
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(src.textContent).then(function () { flash('Copied'); }, fallback);
      } else {
        fallback();
      }
    });
  });
})();
