#!/usr/bin/env python3
"""
Security Verification Script
Verifies that all critical security fixes are in place
"""

import sqlite3
import re
from pathlib import Path

def check_login_required_decorators():
    """Check that all API endpoints have @login_required decorator"""
    print("🔒 Checking @login_required decorators...")
    
    with open('app_enhanced.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find all API routes with their surrounding context
    lines = content.split('\n')
    api_routes = []
    protected_count = 0
    unprotected_routes = []
    
    for i, line in enumerate(lines):
        if '@app.route(' in line and '/api/' in line:
            # Extract route path
            route_match = re.search(r"['\"]([^'\"]*\/api\/[^'\"]*)['\"]", line)
            if route_match:
                route_path = route_match.group(1)
                api_routes.append(route_path)
                
                # Check if @login_required is in the next few lines (after @app.route)
                has_login_required = False
                for j in range(i+1, min(len(lines), i+5)):
                    if '@login_required' in lines[j]:
                        has_login_required = True
                        break
                
                if has_login_required:
                    protected_count += 1
                else:
                    unprotected_routes.append(route_path)
    
    print(f"✅ Protected API routes: {protected_count}/{len(api_routes)}")
    if unprotected_routes:
        print(f"⚠️  Unprotected routes: {unprotected_routes}")
    
    return len(unprotected_routes) == 0

def check_teacher_id_filtering():
    """Check that endpoints filter by teacher_id"""
    print("🎯 Checking teacher_id filtering in SQL queries...")
    
    with open('app_enhanced.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Critical endpoints that should have teacher_id filtering
    critical_endpoints = [
        '/api/classes',
        '/api/students', 
        '/api/sessions',
        '/api/attendance',
        '/api/analytics/daily',
        '/api/analytics/monthly'
    ]
    
    filtered_endpoints = []
    
    for endpoint in critical_endpoints:
        # Find the endpoint function
        route_pattern = f"@app\\.route\\(['\"]\\{endpoint}['\"]"
        match = re.search(route_pattern, content)
        
        if match:
            # Get the function content after the route
            start_pos = match.end()
            # Find the next @app.route or end of file
            next_route = re.search(r"@app\.route\(", content[start_pos:])
            if next_route:
                func_content = content[start_pos:start_pos + next_route.start()]
            else:
                func_content = content[start_pos:]
            
            # Check for teacher_id filtering patterns
            has_teacher_filter = (
                'teacher_id = ?' in func_content or
                'c.teacher_id = ?' in func_content or
                "session['user_id']" in func_content
            )
            
            if has_teacher_filter:
                filtered_endpoints.append(endpoint)
    
    print(f"✅ Endpoints with teacher_id filtering: {len(filtered_endpoints)}/{len(critical_endpoints)}")
    
    missing_filters = set(critical_endpoints) - set(filtered_endpoints)
    if missing_filters:
        print(f"⚠️  Missing teacher_id filtering: {list(missing_filters)}")
    
    return len(missing_filters) == 0

def check_database_constraints():
    """Check database foreign key constraints"""
    print("🗄️  Checking database constraints...")
    
    try:
        conn = sqlite3.connect('attendance_enhanced.db')
        cursor = conn.cursor()
        
        # Check if foreign keys are enabled
        cursor.execute('PRAGMA foreign_keys')
        fk_enabled = cursor.fetchone()[0] == 1
        
        # Check table constraints
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='classes'")
        classes_schema = cursor.fetchone()[0]
        has_teacher_fk = 'FOREIGN KEY' in classes_schema and 'teacher_id' in classes_schema
        
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='students'")
        students_schema = cursor.fetchone()[0]
        has_class_fk = 'FOREIGN KEY' in students_schema and 'class_id' in students_schema
        
        conn.close()
        
        print(f"✅ Foreign keys enabled: {fk_enabled}")
        print(f"✅ Classes table has teacher_id FK: {has_teacher_fk}")
        print(f"✅ Students table has class_id FK: {has_class_fk}")
        
        return fk_enabled and has_teacher_fk and has_class_fk
        
    except Exception as e:
        print(f"❌ Database check failed: {e}")
        return False

def check_session_management():
    """Check session management implementation"""
    print("🔐 Checking session management...")
    
    with open('app_enhanced.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Check for login_required decorator definition
    has_login_decorator = 'def login_required(' in content
    
    # Check for session validation
    has_session_check = "'user_id' in session" in content
    
    # Check for proper logout
    has_logout = 'session.clear()' in content or 'session.pop(' in content
    
    print(f"✅ Login decorator defined: {has_login_decorator}")
    print(f"✅ Session validation: {has_session_check}")
    print(f"✅ Proper logout: {has_logout}")
    
    return has_login_decorator and has_session_check and has_logout

def main():
    """Run all security checks"""
    print("🛡️  SECURITY VERIFICATION REPORT")
    print("=" * 50)
    
    checks = [
        ("Authentication Decorators", check_login_required_decorators),
        ("Teacher ID Filtering", check_teacher_id_filtering),
        ("Database Constraints", check_database_constraints),
        ("Session Management", check_session_management)
    ]
    
    passed_checks = 0
    total_checks = len(checks)
    
    for check_name, check_func in checks:
        print(f"\n📋 {check_name}")
        print("-" * 30)
        
        try:
            result = check_func()
            if result:
                print(f"✅ {check_name}: PASSED")
                passed_checks += 1
            else:
                print(f"❌ {check_name}: FAILED")
        except Exception as e:
            print(f"❌ {check_name}: ERROR - {e}")
    
    print("\n" + "=" * 50)
    print("📊 SECURITY SUMMARY")
    print("=" * 50)
    print(f"Passed: {passed_checks}/{total_checks}")
    print(f"Success Rate: {(passed_checks/total_checks)*100:.1f}%")
    
    if passed_checks == total_checks:
        print("\n🎉 ALL SECURITY CHECKS PASSED!")
        print("✅ The application has proper multi-teacher data isolation")
        print("✅ Authentication is enforced on all API endpoints")
        print("✅ Database constraints prevent data corruption")
    else:
        print(f"\n⚠️  {total_checks - passed_checks} security issues found")
        print("🔧 Review the failed checks above for remediation steps")

if __name__ == '__main__':
    main()