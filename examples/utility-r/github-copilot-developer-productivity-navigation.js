document.addEventListener('click', function(event) {
  var shortcut = event.target.closest('a[data-report-page]');
  if (shortcut) {
    // flexdashboard activates internal page links; move keyboard focus with them.
    event.preventDefault();
    var page = document.getElementById(shortcut.hash.slice(1));
    var heading = page.querySelector('.chart-title');
    heading.setAttribute('tabindex', '-1');
    heading.focus({preventScroll:true});
  }
  if (window.innerWidth < 768 && event.target.closest('.navbar-nav a[data-toggle="tab"]')) {
    var navbar = document.getElementById('navbar');
    var toggle = document.querySelector('.navbar-toggle');
    // Bootstrap ignores hide during opening; finish it for fast menu selections.
    if (navbar.classList.contains('collapsing') && toggle.getAttribute('aria-expanded') === 'true') {
      window.jQuery(navbar).one('shown.bs.collapse', function() {
        window.jQuery(navbar).collapse('hide');
      });
    }
  }
});
