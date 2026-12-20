import { HttpErrorResponse } from '@angular/common/http';
import { Component, inject, signal } from '@angular/core';
import { FormControl, FormGroup, ReactiveFormsModule, Validators } from '@angular/forms';
import { AccountApi, AccountUser, AuthResponse, Submission } from './account-api.service';

@Component({
  selector: 'app-account-panel',
  imports: [ReactiveFormsModule],
  template: `
    <section class="workspace">
      <article class="panel">
        <div class="panel-heading">
          <p class="eyebrow">PHP GATEWAY</p>
          <h2>Your account</h2>
          <p class="panel-description">Sign up or sign in, then save predictions to your history. Accounts and history are stored by the PHP backend.</p>
        </div>

        @if (user(); as u) {
          <p class="account-who">Signed in as <strong>{{ u.name }}</strong> · MovieLens user {{ u.movielens_user_id }}</p>
          <form [formGroup]="submitForm" (ngSubmit)="submit()" class="form-grid">
            <label>
              <span>Movie ID</span>
              <input type="number" formControlName="movieId" min="1" max="1682" />
            </label>
            <button type="submit" [disabled]="busy()">{{ busy() ? 'Saving…' : 'Save prediction' }}</button>
          </form>
          @if (submissions().length) {
            <ul class="account-history">
              @for (s of submissions(); track s.id) {
                <li>{{ s.movie_title }}: predicted {{ s.predicted_rating.toFixed(2) }} {{ s.likely_to_like ? '· likely to like' : '' }}</li>
              }
            </ul>
          } @else {
            <p class="panel-description">No saved predictions yet.</p>
          }
          <button type="button" class="link-button" (click)="signOut()">Sign out</button>
        } @else {
          <form [formGroup]="authForm" (ngSubmit)="authenticate()" class="form-grid">
            @if (mode() === 'register') {
              <label><span>Name</span><input formControlName="name" autocomplete="name" /></label>
              <label><span>MovieLens user (1–943)</span><input type="number" formControlName="movielensUserId" min="1" max="943" /></label>
            }
            <label><span>Email</span><input type="email" formControlName="email" autocomplete="email" /></label>
            <label><span>Password</span><input type="password" formControlName="password" autocomplete="current-password" /></label>
            <button type="submit" [disabled]="busy()">{{ mode() === 'register' ? 'Create account' : 'Sign in' }}</button>
          </form>
          <button type="button" class="link-button" (click)="mode.set(mode() === 'register' ? 'login' : 'register')">
            {{ mode() === 'register' ? 'Have an account? Sign in' : 'New here? Create an account' }}
          </button>
        }
        @if (error()) {
          <p class="error-message" role="alert">{{ error() }}</p>
        }
      </article>
    </section>
  `,
  styleUrls: ['./app.css'],
  styles: `
    .account-who { margin: 0 0 1rem; }
    .account-history { margin: 1rem 0; padding-left: 1.2rem; line-height: 1.7; }
    .link-button { background: none; border: 0; padding: 0; margin-top: .75rem; color: inherit; text-decoration: underline; cursor: pointer; }
  `,
})
export class AccountPanel {
  private readonly api = inject(AccountApi);
  readonly mode = signal<'login' | 'register'>('register');
  readonly user = signal<AccountUser | null>(null);
  readonly submissions = signal<Submission[]>([]);
  readonly busy = signal(false);
  readonly error = signal('');
  private token = '';

  readonly authForm = new FormGroup({
    name: new FormControl('', { nonNullable: true }),
    movielensUserId: new FormControl(1, { nonNullable: true }),
    email: new FormControl('', { nonNullable: true, validators: [Validators.required, Validators.email] }),
    password: new FormControl('', { nonNullable: true, validators: [Validators.required, Validators.minLength(8)] }),
  });

  readonly submitForm = new FormGroup({
    movieId: new FormControl(50, { nonNullable: true, validators: [Validators.required, Validators.min(1)] }),
  });

  authenticate(): void {
    if (this.authForm.invalid) {
      this.error.set('Enter a valid email and a password of at least 8 characters.');
      return;
    }
    const v = this.authForm.getRawValue();
    const call = this.mode() === 'register'
      ? this.api.register({ name: v.name, email: v.email, password: v.password, movielens_user_id: v.movielensUserId })
      : this.api.login(v.email, v.password);
    this.run(call, (res: AuthResponse) => {
      this.token = res.token;
      this.user.set(res.user);
      this.refresh();
    });
  }

  submit(): void {
    if (this.submitForm.invalid) return;
    this.run(this.api.submit(this.token, this.submitForm.getRawValue().movieId), () => this.refresh());
  }

  signOut(): void {
    this.token = '';
    this.user.set(null);
    this.submissions.set([]);
  }

  private refresh(): void {
    this.api.submissions(this.token).subscribe((r) => this.submissions.set(r.submissions));
  }

  private run<T>(call: import('rxjs').Observable<T>, done: (value: T) => void): void {
    this.busy.set(true);
    this.error.set('');
    call.subscribe({
      next: (value) => { this.busy.set(false); done(value); },
      error: (e: HttpErrorResponse) => {
        this.busy.set(false);
        this.error.set(typeof e.error?.error === 'string' ? e.error.error : `Request failed (${e.status}).`);
      },
    });
  }
}
